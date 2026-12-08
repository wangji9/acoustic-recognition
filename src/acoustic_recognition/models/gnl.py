"""Modality-independent state factorization and temporal/synchronized graph learning."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .normality_geometry import evidence, fit_latent


class FactorizedEncoder(nn.Module):
    def __init__(self,input_dim,width=32,latent=16):
        super().__init__()
        self.input=nn.Sequential(nn.Linear(input_dim,width),nn.GELU(),nn.Linear(width,width))
        self.position=nn.Parameter(torch.zeros(8,width))
        layer=nn.TransformerEncoderLayer(width,4,2*width,batch_first=True,dropout=0,activation="gelu")
        self.temporal=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.state=nn.Linear(width,latent)
        self.nuisance=nn.Sequential(nn.Linear(input_dim,width),nn.GELU(),nn.Linear(width,latent))
        self.decode=nn.Sequential(nn.Linear(2*latent,width),nn.GELU(),nn.Linear(width,input_dim))
        self.observation=nn.Linear(latent,3)
        self.velocity=nn.Linear(latent,latent)
        self.graph_q=nn.Linear(latent,latent)
        self.graph_k=nn.Linear(latent,latent)
        self.graph_v=nn.Linear(latent,latent)
        self.relation=nn.Sequential(nn.Linear(latent,width),nn.GELU(),nn.Linear(width,latent))
        self.effect=nn.Sequential(nn.Linear(3*latent,width),nn.GELU(),nn.Linear(width,1))

    def forward(self,x):
        clips,views,steps,_=x.shape
        hidden=self.input(x).flatten(0,1)+self.position[:steps]
        state=self.state(self.temporal(hidden)).unflatten(0,(clips,views))
        nuisance=self.nuisance(x.mean(2))
        decoder=self.decode(torch.cat((state,nuisance.unsqueeze(2).expand_as(state)),dim=-1))
        return state,nuisance,decoder

    def graph(self,z):
        clips,views,steps,latent=z.shape
        grid=torch.arange(views*steps,device=z.device)
        channel,time=grid//steps,grid%steps
        adjacent=((channel[:,None]==channel)&((time[:,None]-time).abs()==1))
        synchronized=(channel[:,None]!=channel)&(time[:,None]==time)
        mask=adjacent | synchronized
        flat=z.flatten(1,2)
        context=F.scaled_dot_product_attention(self.graph_q(flat)[:,None],self.graph_k(flat)[:,None],
                                                 self.graph_v(flat)[:,None],attn_mask=mask)
        predicted=self.relation(context.squeeze(1)).reshape(clips,views,steps,latent)
        residual=(z-predicted).square().mean(-1)
        logits=self.effect(torch.cat((z,predicted,z-predicted),dim=-1)).squeeze(-1)
        return residual,logits


def nuisance_view(x,generator,magnitude):
    n,v,t,d=x.shape
    scale=torch.randn((n,v,1,1),device=x.device,generator=generator)*magnitude
    offset=torch.randn((n,v,1,d),device=x.device,generator=generator)*magnitude
    noise=torch.randn(x.shape,device=x.device,generator=generator)*magnitude*.2
    dtype=x.dtype
    augmented=x*(1+scale)+offset+noise
    attrs=torch.stack((scale.reshape(n,v).to(dtype),offset.square().mean((2,3)).sqrt(),
                       noise.square().mean((2,3)).sqrt()),-1)
    return augmented,attrs


def counterfactual(x,generator,kind):
    """Rearrange normal data while preserving sample values or local patch scales."""
    steps=x.size(2)
    if kind==0:
        order=torch.arange(steps,device=x.device)
        order[2:6]=order[2:6].flip(0)
        return x[:,:,order],.45
    if kind==1:
        if x.size(1)>1:
            return torch.cat((x[:,:1],x[:,1:].roll(2,2)),dim=1),.55
        return torch.cat((x[:,:,:4],x.roll(1,0)[:,:,4:]),dim=2),.55
    if kind==2:
        return torch.cat((x[:,:,:3],x.roll(1,0)[:,:,3:6],x[:,:,6:]),dim=2),.75
    start=int(torch.randint(1,steps-2,(),generator=generator,device=x.device))
    ramp=torch.zeros_like(x[...,:1])
    ramp[:,:,start:start+2]=1
    return torch.lerp(x,x.roll(1,0),ramp*.55),.35


def episode_loss(model,query,support,mode,rng,kind):
    z,nuisance,reconstruction=model(query)
    varied,attrs=nuisance_view(query,rng,.23)
    alt,n_alt,_=model(varied)
    invariant=F.mse_loss(z,alt)
    flat=z.flatten(0,2)
    centered=flat-flat.mean(0)
    covariance=centered.T@centered/(len(flat)-1)
    off=covariance-torch.diag_embed(covariance.diagonal())
    variance=F.relu(.65-(covariance.diag()+1e-4).sqrt()).mean()
    loss=.9*invariant+variance+.08*off.square().mean()
    loss=loss+.7*F.smooth_l1_loss(reconstruction,query)+.2*F.mse_loss(model.observation(n_alt-nuisance),attrs)
    state_support=model(support)[0]
    adapted=.75*state_support.mean((0,1,2))+.25*z[:8].mean((0,1,2))
    loss=loss+.10*(z[8:]-adapted).square().mean()
    velocity=z.diff(dim=2)
    target=velocity[:,:,1:]
    loss=loss+.20*F.smooth_l1_loss(model.velocity(velocity[:,:,:-1]),target)
    if mode!="invariant":
        changed,strength=counterfactual(query,rng,kind)
        altered=model(changed)[0]
        sensitivity=(altered-z).square().mean((1,2,3)).add(1e-5).sqrt()
        loss=loss+.4*(sensitivity-strength).square().mean()
        if mode=="relational":
            normal_error,normal_score=model.graph(z)
            broken_error,broken_score=model.graph(altered)
            delta=(broken_score-normal_score).mean((1,2))
            loss=loss+.25*normal_error.mean()+.35*F.softplus(.25-delta).mean()
            loss=loss+.10*F.softplus(.08+normal_error.mean((1,2))-broken_error.mean((1,2))).mean()
    return loss


def fit(source,mode,seed,device,callback,epochs=64):
    torch.manual_seed(seed)
    rng=torch.Generator(device=device).manual_seed(seed)
    held=[c for i,c in enumerate(source) if i%5==0]
    train=[c for i,c in enumerate(source) if i%5!=0]
    values=torch.as_tensor(np.concatenate([c.train for c in train]),device=device)
    mean=values.mean((0,1,2))
    scale=values.std((0,1,2)).clamp_min(.08)
    norm=lambda x:((torch.as_tensor(x,device=device)-mean)/scale).clamp(-8,8)
    episodes=[norm(c.train) for c in train]
    validation=[norm(c.train) for c in held]
    model=FactorizedEncoder(len(mean)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0001)
    best=math.inf
    checkpoint=None
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        for step in range(8):
            domain=int(torch.randint(len(episodes),(),generator=rng,device=device))
            peer=(domain+1+step%(len(episodes)-1)) % len(episodes)
            pool=episodes[domain]
            query=pool[torch.randint(len(pool),(64,),device=device,generator=rng)]
            support=episodes[peer][torch.randint(len(episodes[peer]),(12,),device=device,generator=rng)]
            optimizer.zero_grad(set_to_none=True)
            loss=episode_loss(model,query,support,mode,rng,step%4)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            probe=torch.Generator(device=device).manual_seed(seed+71)
            errors=[]
            for i,pool in enumerate(validation):
                batch=pool[torch.randperm(len(pool),generator=probe,device=device)[:64]]
                errors.append(episode_loss(model,batch,episodes[i][:12],mode,probe,i%4))
            val=torch.stack(errors).mean().item()
        callback(dict(epoch=epoch,train_loss=torch.stack(losses).mean().item(),validation_loss=val))
        if val<best:
            best=val
            checkpoint={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            selected=epoch
        scheduler.step()
    model.load_state_dict(checkpoint)
    return model.eval(),mean,scale,selected


@torch.inference_mode()
def embed(data,model,mean,scale,device):
    states,relations=[],[]
    for x in np.array_split(data,max(1,len(data)//96)):
        x=((torch.as_tensor(x,device=device)-mean)/scale).clamp(-8,8)
        if model is None:
            z=x
            graph=(x[:,:,1:-1]-(x[:,:,:-2]+x[:,:,2:])*.5).square().mean((1,2,3))
        else:
            z=model(x)[0]
            res,score=model.graph(z)
            graph=res.mean((1,2))+.25*score.mean((1,2))
        states.append(z.mean(1))
        relations.append(graph)
    return torch.cat(states),torch.cat(relations)


def normal_reference(z,seed):
    return fit_latent(z,10,seed,6)


def adapt(reference,support,strength):
    if len(support)==0:
        return reference
    centers=reference["centers"]
    flat=support.flatten(0,1)
    nearest=torch.cdist(flat,centers).argmin(1)
    residual=flat-centers[nearest]
    shift=(residual.sum(0)/(len(residual)+16))*strength
    means=centers.clone()
    variance=reference["variance"].clone()
    for i in range(len(centers)):
        own=residual[nearest==i]
        if len(own):
            local=(own.sum(0)+16*shift)/(len(own)+16)
            means[i]=centers[i]+local
            variance[i]=(reference["variance"][i]*32+(own-local).square().sum(0))/(32+len(own))
        else:
            means[i]=centers[i]+shift
    return {**reference,"centers":means,"variance":variance}


def components(z,relation,reference):
    geom=evidence(z,reference)
    return torch.cat((geom,relation[:,None]),dim=1)
