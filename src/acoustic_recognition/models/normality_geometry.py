"""Normal-only position, local tangent and relation scores on ordered tokens."""

import torch
from torch.nn.functional import normalize
from sklearn.cluster import KMeans


def tokens(data,device):
    values=torch.as_tensor(data,device=device,dtype=torch.float32)
    return values[:,0] if values.ndim==4 else values


def project(x,state):
    return (x-state["mean"]) @ state["axes"]


def fit_latent(z,states,seed,rank=6):
    """Prototype-local position variance and tangent bases regularized by global variation."""
    points=z.flatten(0,1)
    model=KMeans(n_clusters=states,n_init=3,random_state=seed).fit(points.cpu().numpy())
    center=torch.as_tensor(model.cluster_centers_,device=z.device)
    labels=torch.as_tensor(model.labels_,device=z.device).reshape(z.shape[:2])
    velocity=z.diff(dim=1)
    shared_pos=points.var(0,unbiased=False).clamp_min(1e-6)
    shared_vel=velocity.square().mean((0,1)).clamp_min(1e-6)
    variances,axes,scales,drift=[],[],[],[]
    for i in range(states):
        residual=points[labels.flatten()==i]-center[i]
        variances.append((residual.square().sum(0)+24*shared_pos)/(len(residual)+24))
        motion=velocity[labels[:,:-1]==i]
        mean=motion.sum(0)/(len(motion)+12)
        drift.append(mean)
        normalized=(motion-mean)/shared_vel.sqrt()
        local=normalized.T@normalized/(len(motion)+12)
        _,basis=torch.linalg.eigh(local)
        tangent=basis[:,-min(rank,z.shape[-1]):]
        axes.append(tangent)
        scales.append((local.diag().sum()-(tangent*(local@tangent)).sum()).clamp_min(.1))
    return dict(centers=center,variance=torch.stack(variances),axes=torch.stack(axes),
                velocity_scale=shared_vel.sqrt(),drift=torch.stack(drift),outside=torch.stack(scales))


def top_mean(values):
    return .75*values.mean(1)+.25*values.amax(1)


def evidence(z,state):
    delta=z[:,:,None]-state["centers"]
    position=(delta.square()/state["variance"]).mean(-1)
    ids=delta.square().mean(-1).argmin(-1)[:,:-1]
    motion=(z.diff(dim=1)-state["drift"][ids])/state["velocity_scale"]
    basis=state["axes"][ids]
    inside=(motion.unsqueeze(-1)*basis).sum(-2)
    outside=(motion.square().sum(-1)-inside.square().sum(-1)).clamp_min(0)/state["outside"][ids]
    local=z[:,1:-1]-(z[:,:-2]+z[:,2:])*.5
    relation=(local/state["velocity_scale"]).square().mean(-1)
    return torch.stack((top_mean(position.amin(-1)),top_mean(outside),top_mean(relation)),dim=1)


def fit(features,train,val,config,device):
    torch.manual_seed(config["seed"])
    x=tokens(features,device)
    normal=x[train]
    flat=normal.flatten(0,1)
    loc=flat.mean(0)
    rank=min(config["components"],flat.shape[-1])
    _,_,basis=torch.pca_lowrank(flat-loc,q=min(rank+6,flat.shape[-1]),center=False,niter=3)
    projection=dict(mean=loc,axes=basis[:,:rank])
    z=project(normal,projection)
    zval=project(x[val],projection)
    mode=config["geometry_score"]
    if mode=="knn":
        fit_state=dict(bank=z.mean(1))
    elif mode=="cosine":
        fit_state=dict(bank=normalize(normal.mean(1),dim=-1))
    elif mode in ("mahalanobis","velocity"):
        center=z.mean((0,1))
        d=z.flatten(0,1)-center
        cov=d.T@d/len(d)
        cov=.9*cov+.1*cov.diag().mean()*torch.eye(rank,device=device)
        v=z.diff(dim=1).flatten(0,1)
        _,_,v_basis=torch.pca_lowrank(v,q=8,center=False)
        fit_state=dict(center=center,precision=torch.linalg.inv(cov),velocity_basis=v_basis)
    else:
        fit_state=fit_latent(z,config["prototypes"],config["seed"],config["tangent_dim"])
        known=evidence(zval,fit_state)
        quartiles=torch.quantile(known,torch.tensor([.25,.5,.75],device=device),dim=0)
        fit_state.update(median=quartiles[1],scale=(quartiles[2]-quartiles[0]).clamp_min(1e-5))
        if mode=="geometry_residual":
            bank=normalize(normal.mean(1),dim=-1)
            fit_state["bank"]=bank
            raw=cosine_score(x[val],bank,config["k"])
            bounds=torch.quantile(raw,torch.tensor([.25,.5,.75],device=device))
            fit_state.update(anchor_center=bounds[1],anchor_scale=(bounds[2]-bounds[0]).clamp_min(1e-6))
    return dict(projection={k:v.cpu() for k,v in projection.items()},
                fit={k:v.cpu() for k,v in fit_state.items()}),[]


def cosine_score(x,bank,k):
    return (1-normalize(x.mean(1),dim=-1)@bank.T).topk(k,largest=False).values.mean(1)


@torch.inference_mode()
def predict(features,state,config,device):
    x=tokens(features,device)
    z=project(x,{k:v.to(device) for k,v in state["projection"].items()})
    s={k:v.to(device) for k,v in state["fit"].items()}
    mode=config["geometry_score"]
    if mode=="knn":
        score=torch.cdist(z.mean(1),s["bank"]).topk(config["k"],largest=False).values.mean(1)
    elif mode=="cosine":
        score=cosine_score(x,s["bank"],config["k"])
    elif mode in ("mahalanobis","velocity"):
        d=z-s["center"]
        score=top_mean(((d@s["precision"])*d).mean(-1).clamp_min(0))
        if mode=="velocity":
            v=z.diff(dim=1)
            preserved=(v@s["velocity_basis"]).square().sum(-1)/v.square().sum(-1).clamp_min(1e-7)
            score=score*(1+top_mean(1-preserved))
    else:
        w=torch.as_tensor(config["geometry_weights"],device=device,dtype=z.dtype)
        score=((evidence(z,s)-s["median"])/s["scale"])@w/w.sum()
        if mode=="geometry_residual":
            anchor=(cosine_score(x,s["bank"],config["k"])-s["anchor_center"])/s["anchor_scale"]
            score=anchor+.15*score.tanh()
    return score.cpu().numpy()
