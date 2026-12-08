"""Learn paired normal acoustic views, then measure normal-neighbour density per band."""

import torch

from . import reference_bank


def project_view(x, rank):
    center = x.mean(0)
    _,singular,axes = torch.linalg.svd(x-center,full_matrices=False)
    scaling = singular[:rank].clamp_min(singular[0]*.03)/len(x)**.5
    return center, axes[:rank].T/scaling


def transform(features, states, mode, device):
    bands = []
    for i,s in enumerate(states):
        a,b = torch.as_tensor(features[:,i],device=device).split([s["mx"].numel(),s["my"].numel()],dim=-1)
        x = (a-s["mx"].to(device)) @ s["px"].to(device)
        y = (b-s["my"].to(device)) @ s["py"].to(device)
        if mode=="separate":
            out = torch.cat((x,y),dim=-1)
        else:
            x,y=x @ s["left"].to(device),y @ s["right"].to(device)
            out = x+y if mode=="shared" else x-y
        bands.append(out)
    return torch.stack(bands,dim=1).cpu().numpy()


def fit(features, train, validation, domains, config, device):
    states = []
    for i in range(features.shape[1]):
        x,y = torch.as_tensor(features[train,i],device=device).split([config["encoder_dim"],features.shape[-1]-config["encoder_dim"]],dim=-1)
        mx,px = project_view(x,config["components"])
        my,py = project_view(y,config["components"])
        cross = ((x-mx) @ px).T @ ((y-my) @ py)/len(x)
        left,_,right = torch.linalg.svd(cross,full_matrices=False)
        states.append({k:v.cpu() for k,v in dict(mx=mx,px=px,my=my,py=py,left=left,right=right.T).items()})
    paired = transform(features,states,config["relation"],device)
    bank,_ = reference_bank.fit(paired,train,domains,{**config,"model":"local_knn"},validation)
    return dict(views=states,bank=bank),[]


def predict(features,state,config,device):
    paired=transform(features,state["views"],config["relation"],device)
    return reference_bank.predict(paired,state["bank"],{**config,"model":"local_knn"})
