"""Relative-context, counterfactual and domain-structured acoustic scoring."""

import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans

from ..early_stopping import EarlyStopping
from . import evidence_router
from .mechanical_evidence import compress, environment, mechanics


class RelativeContext(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.context = context
        self.machine = nn.Linear(width+13,width)
        self.environment = nn.Linear(width+13+6,width)
        self.query = nn.Linear(width,width)
        self.keys = nn.Linear(width,width)
        self.values = nn.Linear(width,width)
        self.context_output = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width))
        self.background = nn.Linear(width,width)
        self.decoder = nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,width))
        self.effect = nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,1))
        self.concepts = nn.Linear(width,6)
        self.language = nn.Linear(width,6)
        self.far_reliability = nn.Linear(7,1)
        self.expert_effect = nn.Linear(3*width,6)
        self.expert_router = nn.Linear(width,6)
        self.mechanical_router=nn.Linear(width,6)
        self.relation = nn.Parameter(torch.zeros(3))

    def encode(self,x):
        width=self.query.in_features
        z, delta, acoustic=x.split((width,width,38),dim=-1)
        machine=F.layer_norm(self.machine(torch.cat((z,acoustic[...,:13]),-1)),(width,))
        env=self.environment(torch.cat((delta,acoustic[...,13:26],acoustic[...,32:]),-1))
        return z, machine, env

    def forward(self,x,anchors):
        z, machine, env = self.encode(x)
        n,t,b,width=machine.shape
        flat=machine.flatten(1,2)
        index=torch.arange(t*b,device=x.device)
        time,band=index//b,index%b
        neighbor_time=((time[:,None]-time).abs()==1)&(band[:,None]==band)
        neighbor_band=((band[:,None]-band).abs()==1)&(time[:,None]==time)
        reference=anchors[None].expand(n,-1,-1)
        mask=torch.ones((t*b,t*b),device=x.device,dtype=torch.bool)
        bias=torch.zeros_like(mask,dtype=x.dtype)
        if self.context!="none" and self.context!="freq":
            mask &= ~neighbor_time
            bias = bias + neighbor_time*self.relation[0]
        if self.context in ("freq","dual","both"):
            mask &= ~neighbor_band
            bias = bias + neighbor_band*self.relation[1]
        stereo=self.context in ("dual","gated")
        if self.context=="gated":
            geometry=torch.cat((x[...,-6:],x[...,width:2*width].square().mean(-1,keepdim=True)),-1)
            confidence=self.far_reliability(geometry).sigmoid()
            env=env*confidence
        if stereo:
            context=torch.cat((flat,env.flatten(1,2),reference),dim=1)
            bias=torch.cat((bias.masked_fill(mask,-torch.inf),
                            torch.eye(t*b,device=x.device).mul(self.relation[2]).masked_fill(~torch.eye(t*b,device=x.device,dtype=torch.bool),-torch.inf),
                            bias.new_zeros((t*b,reference.size(1)))),dim=1)
        else:
            context=torch.cat((flat,reference),dim=1)
            bias=torch.cat((bias.masked_fill(mask,-torch.inf),bias.new_zeros((t*b,reference.size(1)))),dim=1)
        attention=F.scaled_dot_product_attention(self.query(flat)[:,None],self.keys(context)[:,None],
                                                   self.values(context)[:,None],attn_mask=bias)
        expected=self.context_output(attention.squeeze(1).reshape(n,t,b,width))
        state=expected.mean(1,keepdim=True)
        environmental=env if stereo else torch.zeros_like(env)
        counterfactual=self.decoder(torch.cat((expected,environmental,state*environmental),-1))
        background=self.background(environmental)
        reference_dist=(z-expected).square().mean(-1)
        background_dist=(z-background).square().mean(-1)
        frozen_error=(z-(z.sum(1,keepdim=True)-z)/(t-1)).square().mean(-1)
        gap=reference_dist-frozen_error
        concept_values=self.concepts(machine)
        concept=(concept_values-x[...,2*width+26:2*width+32]).square().mean(-1)
        effect_input=torch.cat((machine,expected,machine-expected),-1)
        effect=self.effect(effect_input).squeeze(-1)
        if self.context=="gated":
            mixture=self.expert_router(expected).log_softmax(-1)
            effect=effect+.5*(mixture+self.expert_effect(effect_input)).logsumexp(-1)
        result=dict(context=reference_dist,relative=reference_dist-.25*background_dist,
                    counterfactual=(z-counterfactual).square().mean(-1),
                    effect=effect,
                    gap=gap,frozen_error=frozen_error,concept=concept,concept_values=concept_values,
                    machine=machine,env=env,expected=expected)
        return result


def prepare(features,state,device):
    z,delta,measured = compress(torch.as_tensor(features,device=device))
    basis,center,scale,loc,spread=(state[k].to(device) for k in ("basis","center","scale","location","spread"))
    return torch.cat(((z-center)@basis/scale,delta@basis/scale,(measured-loc)/spread),-1).clamp(-10,10)


def pool(t):
    return .75*t.mean((1,2))+.25*t.flatten(1).topk(4,dim=1).values.mean(1)


def learn_manifold(tokens,groups,count,seed):
    data=tokens.mean((1,2))
    model=KMeans(n_clusters=count,n_init=4,random_state=seed).fit(data.cpu().numpy())
    centers=torch.as_tensor(model.cluster_centers_,device=data.device)
    ids=torch.as_tensor(model.labels_,device=data.device)
    base=data.var(0,unbiased=False).clamp_min(.02)
    shifts,scales=[],[]
    for i,center in enumerate(centers):
        group=(ids==i)
        scales.append(.55*(data[group]-center).square().mean(0)+.45*base)
        shift=(data[group & groups]-center).sum(0)/(float((group & groups).sum())+4)
        shifts.append(shift)
    scales=torch.stack(scales)
    return dict(centers=centers, scales=scales, shift=torch.stack(shifts))


def manifold_distance(z,state,global_only=False):
    centers=state["centers"]
    scales=state["scales"]
    center=centers.mean(0,keepdim=True) if global_only else torch.cat((centers,centers+state["shift"]))
    scale=scales.mean(0,keepdim=True) if global_only else scales.repeat(2,1)
    return ((z.mean((1,2))[:,None]-center).square()/scale).mean(-1).amin(-1)


def columns(result, state, config):
    context=pool(result["relative"])
    counterfactual=pool(result["counterfactual"])
    effect=pool(result["effect"])
    latent=result["machine"]
    if config.get("concept_supervision"):
        latent=torch.cat((latent,result["concept_values"]),-1)
    manifold=manifold_distance(latent,state,config.get("global_only",False))
    return torch.stack((context,counterfactual,effect,manifold,pool(result["gap"]),pool(result["concept"])),dim=1)


def objective(model,batch,anchors,config,generator=None,language=None):
    width=config["adapter_width"]
    env=environment(batch,width,generator)
    clean, nuisance=model(batch,anchors),model(env,anchors)
    loss=clean["context"].mean()+.6*clean["counterfactual"].mean()
    loss=loss+.4*F.smooth_l1_loss(clean["expected"],nuisance["expected"])
    if config.get("concept_supervision"):
        loss=loss+.5*clean["concept"].mean()
    if language is not None:
        pred=model.language(clean["machine"].mean((1,2))).log_softmax(-1)
        loss=loss+.25*F.kl_div(pred,language,reduction="batchmean")
    if config.get("pair_rank"):
        router=model.mechanical_router if config.get("learn_mechanical_mix") else None
        faulty,mask=mechanics(batch,width,generator,config.get("effect_family"),router)
        synthetic=model(faulty,anchors)
        synthetic_env=model(environment(faulty,width,generator),anchors)
        # One-dimensional logit estimates the conditional H1/H0 density ratio on matched synthetic pairs.
        score=pool(synthetic["effect"])-pool(clean["effect"])
        loss=loss+F.softplus(.35-score).mean()
        loss=loss+.35*(F.softplus(clean["effect"]).mean()+F.softplus(-synthetic["effect"][mask]).mean())
        loss=loss+.20*F.smooth_l1_loss(synthetic["effect"],synthetic_env["effect"])
        # Sparse templates can cover the full grid when mixed, so normalize masked loss by its support.
        unchanged=(~mask).float()
        local=F.smooth_l1_loss(synthetic["effect"],clean["effect"],reduction="none")
        loss=loss+.15*(local*unchanged).sum()/unchanged.sum().clamp_min(1)
        if config.get("hard_normal"):
            hard=pool(nuisance["effect"])
            loss=loss+.25*F.softplus(.35+hard-pool(synthetic_env["effect"])).mean()
    if config.get("structured"):
        near=(clean["machine"]-nuisance["machine"]).square().mean()
        spread=clean["machine"].mean((1,2)).std(0).mean()
        loss=loss+.15*near+.1*F.relu(.3-spread)
    if config.get("rank_distill"):
        # Pairwise soft teacher consensus over normal-only acoustic evidence.
        teachers=torch.stack((pool(clean["relative"]),pool(clean["counterfactual"]),
                              pool(clean["concept"])),dim=-1).detach()
        teachers=(teachers-teachers.mean(0))/teachers.std(0).clamp_min(.03)
        preference=(teachers-teachers.roll(1,0)).sigmoid().mean(1)
        student=pool(clean["effect"])
        loss=loss+.35*F.binary_cross_entropy_with_logits(student-student.roll(1),preference)
    return loss


@torch.no_grad()
def evaluate(model,data,anchors,group,config):
    hidden=torch.cat([model.encode(x)[1] for x in data.split(64)])
    if config.get("concept_supervision"):
        hidden=torch.cat((hidden,model.concepts(hidden)),-1)
    return learn_manifold(hidden,group,config["prototypes"],config["seed"])


def fit(features,train,val,domains,config,device,on_epoch,on_validate,on_train,teacher=None):
    torch.manual_seed(config["seed"])
    width=config["adapter_width"]
    encoder,_,measured=compress(torch.as_tensor(features[train],device=device))
    vector=encoder.flatten(0,2)
    center=vector.mean(0)
    _,values,basis=torch.pca_lowrank(vector-center,q=width+4,center=False,niter=3)
    loc=measured.mean((0,1,2))
    spread=measured.std((0,1,2)).clamp_min(.009)
    state=dict(center=center,basis=basis[:,:width],scale=(values[:width]/math.sqrt(len(vector))).clamp_min(.02),
               location=loc,spread=spread)
    data=torch.cat([prepare(x,state,device) for x in np.array_split(features, max(1,len(features)//100))])
    fit_data=data[train]
    language=None
    if teacher is not None:
        path=Path(os.environ["ACOUSTIC_FOUNDATION_ROOT"])/"clap/acoustic-attribute-prompts.npz"
        text=F.normalize(torch.as_tensor(np.load(path)["embeddings"],device=device),dim=-1)
        audio=F.normalize(torch.as_tensor(teacher,device=device).flatten(1),dim=-1)
        language=(audio@text.T/.07).softmax(-1)
    train_ids=np.asarray(train)
    # Train-only context anchors from distinct normal operating states.
    centers=KMeans(n_clusters=config["prototypes"],n_init=4,random_state=config["seed"]).fit(fit_data[...,:width].mean((1,2)).cpu())
    anchors=torch.as_tensor(centers.cluster_centers_,device=device,dtype=fit_data.dtype)
    model=RelativeContext(width,config["context"]).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"])
    patience=EarlyStopping(config)
    history=[]
    best=math.inf
    for epoch in range(1,config["epochs"]+1):
        on_train(epoch)
        model.train()
        losses=[]
        for ids in torch.randperm(len(train),device=device).split(config["batch_size"]):
            optim.zero_grad(set_to_none=True)
            labels=language[train_ids[ids.cpu().numpy()]] if language is not None else None
            loss=objective(model,fit_data[ids],anchors,config,language=labels)
            loss.backward()
            optim.step()
            losses.append(loss.detach()*len(ids))
        on_validate(epoch)
        model.eval()
        with torch.no_grad():
            generator=torch.Generator(device=device).manual_seed(config["seed"]+100)
            value=objective(model,data[val],anchors,config,generator,language[val] if language is not None else None).item()
        row=dict(epoch=epoch,train_loss=(sum(losses)/len(train)).item(),validation_loss=value,
                 learning_rate=config["learning_rate"])
        on_epoch(row)
        history.append(row)
        if value<best:
            best=value
            state["best_epoch"]=epoch
            state["weights"]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if patience.reached(epoch,value):
            break
    model.load_state_dict(state["weights"])
    model.eval()
    group=torch.as_tensor(domains[train]=="target",device=device)
    state.update(evaluate(model,fit_data,anchors,group,config),anchors=anchors)
    with torch.inference_mode():
        stats=torch.cat([columns(model(x,anchors),state,config) for x in data[val].split(64)])
    lo,mid,hi=torch.quantile(stats,torch.tensor([.25,.50,.75],device=device),dim=0)
    state.update(calibration=mid,iqr=(hi-lo).clamp_min(.03))
    if config.get("learn_score_weights"):
        normal=data[val]
        gen=torch.Generator(device=device).manual_seed(config["seed"]+500)
        with torch.no_grad():
            synthetic=[]
            for family in range(6):
                altered,_=mechanics(normal,width,gen,family)
                raw=columns(model(altered,anchors),state,config)
                synthetic.append((raw-mid)/state["iqr"])
        reference=((stats-mid)/state["iqr"]).detach().clone()
        state["score_weights"]=rank_weights(reference,torch.stack(synthetic),config["score_weights"])
        state["calibration_audit"]=audit_perturbations(model,normal,anchors,width,gen,state,config)
    if "routing" in config:
        normal=data[val]
        gen=torch.Generator(device=device).manual_seed(config["seed"]+500)
        altered,_=mechanics(normal,width,gen)
        with torch.no_grad():
            probe=columns(model(altered,anchors),state,config)
            weights=torch.as_tensor(config["score_weights"],device=device,dtype=stats.dtype)
            paired=[((s-mid)/state["iqr"])@weights/weights.sum() for s in (stats,probe)]
        state.update(evidence_router.fit(normal,altered,*paired,width,config["route_budget"]))
    return {k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in state.items()},history


@torch.inference_mode()
def audit_perturbations(model,normal,anchors,width,generator,state,config):
    observed=model(normal,anchors)
    perturbed=model(environment(normal,width,generator),anchors)
    audit=[]
    for name in ("frozen_error","context","gap"):
        a,b=(pool(r[name]) for r in (observed,perturbed))
        audit.append(dict(kind="microphone_response",term=name,clips=len(a),
                          median_absolute_change=float((b-a).abs().median()),pairwise_win_rate=""))
    for family in range(6):
        modified,_=mechanics(normal,width,generator,family)
        affected=model(modified,anchors)
        scores=[((columns(r,state,config)-state["calibration"])/state["iqr"]) @ state["score_weights"]
                for r in (observed,affected)]
        error=scores[1]-scores[0]
        audit.append(dict(kind="synthetic_pair",term=family,clips=len(error),
                          median_absolute_change=float(error.abs().median()),pairwise_win_rate=float((error>0).float().mean())))
    return audit


def rank_weights(normal,synthetic,initial):
    enabled=torch.as_tensor(initial,device=normal.device)>0
    prior=torch.as_tensor(initial,device=normal.device,dtype=normal.dtype)[enabled]
    prior=prior/prior.sum()
    logits=nn.Parameter(prior.log().clone())
    optimizer=torch.optim.AdamW([logits],lr=.04)
    for _ in range(80):
        weights=logits.softmax(0)
        original=normal[:,enabled]@weights
        anomaly=synthetic[:,:,enabled]@weights
        high_normal=original.topk(max(1,len(original)//10)).values.mean()
        ranking=F.softplus(.4+original-anomaly).mean()
        low_fpr=F.softplus(.15+high_normal-anomaly).mean()
        loss=ranking+.15*low_fpr+.5*(weights-prior).square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    result=torch.zeros(len(initial),device=normal.device)
    result[enabled]=logits.detach().softmax(0)
    return result


@torch.inference_mode()
def evidence(features,state,config,device):
    s={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in state.items()}
    model=RelativeContext(config["adapter_width"],config["context"]).to(device)
    model.load_state_dict(s["weights"])
    model.eval()
    scores,masks=[],[]
    start=0
    for chunk in np.array_split(features,max(1,len(features)//64)):
        data=prepare(chunk,s,device)
        if "routing" in config:
            cheap,query=evidence_router.select(data,s,config["adapter_width"],config["routing"],config["route_budget"],start)
        else:
            cheap=torch.zeros(len(data),device=device)
            query=torch.ones(len(data),device=device,dtype=torch.bool)
        if query.any():
            raw=columns(model(data[query],s["anchors"]),s,config)
            norm=(raw-s["calibration"])/s["iqr"]
            weights=s.get("score_weights",torch.as_tensor(config["score_weights"],device=device,dtype=norm.dtype))
            refined=norm@weights/weights.sum()
            cheap[query]=refined if config.get("routing") in (None,"full") else .5*cheap[query]+.5*refined
        scores.append(cheap.cpu().numpy())
        masks.append(query.cpu().numpy())
        start+=len(chunk)
    return np.concatenate(scores),np.concatenate(masks)


def predict(features,state,config,device):
    return evidence(features,state,config,device)[0]
