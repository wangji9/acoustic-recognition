"""Context-conditioned frequency-band normality with few-shot target offsets."""

import numpy as np
import torch
from torch.nn.functional import normalize
from sklearn.cluster import KMeans


def fit(features,train,domains,config,device):
    torch.manual_seed(config["seed"])
    normal=normalize(torch.as_tensor(features[train],device=device),dim=-1)
    source=torch.as_tensor(domains[train]=="source",device=device)
    operating=normalize(normal.mean(1),dim=-1)
    mixture=KMeans(n_clusters=config["prototypes"],n_init=5,random_state=config["seed"]).fit(
                 operating[source].cpu().numpy())
    refs=torch.as_tensor(mixture.cluster_centers_,device=device,dtype=normal.dtype)
    assignments=torch.cdist(operating,refs).argmin(1)
    state=dict(operating=refs.cpu())
    bands=[]
    for x in normal.unbind(1):
        center=x[source].mean(0)
        rank=config["components"]
        _,_,axes=torch.pca_lowrank(x[source]-center,q=rank+6,niter=3,center=False)
        axes=axes[:,:rank]
        y=(x-center)@axes
        shared=y[source].var(0,unbiased=False).clamp_min(1e-6)
        global_target=y[~source].mean(0)*.7
        centers,variance,target=[],[],[]
        for i in range(len(refs)):
            src=(assignments==i)&source
            tgt=(assignments==i)&(~source)
            count=src.sum()
            centroid=y[src].sum(0)/(count+2)
            covariance=((y[src]-centroid).square().sum(0)+12*shared)/(count+12)
            shift=((y[tgt]-centroid).sum(0)+3*global_target)/(tgt.sum()+4)
            centers.append(centroid)
            variance.append(covariance)
            target.append(centroid+shift)
        band=dict(center=center,axes=axes,shared=shared,centers=torch.stack(centers),
                  variation=torch.stack(variance),target=torch.stack(target))
        bands.append({k:v.cpu() for k,v in band.items()})
    state["bands"]=bands
    return state,[]


@torch.inference_mode()
def predict(features,state,config,device):
    data=normalize(torch.as_tensor(features,device=device),dim=-1)
    route=torch.cdist(normalize(data.mean(1),dim=-1),state["operating"].to(device)).square()
    logits=(-route/.025).log_softmax(-1)
    evidence=[]
    for x,band in zip(data.unbind(1),state["bands"],strict=True):
        b={k:v.to(device) for k,v in band.items()}
        y=(x-b["center"])@b["axes"]
        dist=((y[:,None]-b["centers"]).square()/b["variation"]).mean(-1)
        if config["target_calibration"]:
            target=((y[:,None]-b["target"]).square()/b["variation"]).mean(-1)+.2
            dist=torch.minimum(dist,target)
        conditional_gaussian=-.5*(dist+(b["variation"]/b["shared"]).log().mean(-1))
        evidence.append(-(conditional_gaussian+logits).logsumexp(-1))
    return torch.stack(evidence).mean(0).cpu().numpy()
