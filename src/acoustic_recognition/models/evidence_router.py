"""Budgeted clip routing fitted on normal and matched counterfactual clips."""

import torch
from torch import nn
from torch.nn import functional as F


def inputs(data,state,width):
    near=torch.cat((data[...,:width],data[...,2*width:2*width+13]),-1)
    delta=(near-state["route_mean"])/state["route_scale"]
    patches=delta.square().mean(-1)
    score=patches.mean((1,2))
    variability=patches.flatten(1).std(1)
    conflict=data[...,width:2*width].square().mean((1,2,3))
    incoherence=1-data[...,-6:-2].sigmoid().mean((1,2,3))
    return torch.stack((score,variability,conflict,incoherence),1)


def network(device):
    return nn.Sequential(nn.Linear(4,8),nn.SiLU(),nn.Linear(8,1)).to(device)


def fit(normal,altered,full_normal,full_altered,width,budget):
    near=torch.cat((normal[...,:width],normal[...,2*width:2*width+13]),-1)
    state=dict(route_mean=near.mean((0,1,2)),route_scale=near.std((0,1,2)).clamp_min(.05))
    normal_ev,altered_ev=(inputs(x,state,width) for x in (normal,altered))
    state["route_center"]=normal_ev.mean(0)
    state["route_spread"]=normal_ev.std(0).clamp_min(.01)
    n,a=(normalize(ev,state) for ev in (normal_ev,altered_ev))
    probe=(full_altered-full_normal).detach()
    cheap_margin=a[:,0]-n[:,0]
    gain=(F.softplus(.5-cheap_margin)-F.softplus(.5-probe)).clamp(-2,2)
    net=network(normal.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.025)
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        pred=net(torch.cat((n,a))).flatten()
        loss=F.smooth_l1_loss(pred,torch.cat((gain,gain)))
        loss.backward()
        opt.step()
    with torch.no_grad():
        state["route_weights"]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        state["route_threshold"]=torch.quantile(net(n).flatten(),1-budget)
    return state


def normalize(x,state):
    return (x-state["route_center"])/state["route_spread"]


def select(data,state,width,policy,budget,start):
    features=normalize(inputs(data,state,width),state)
    cheap=features[:,0]
    if policy=="full":
        return cheap,torch.ones_like(cheap,dtype=torch.bool)
    if policy=="cheap":
        return cheap,torch.zeros_like(cheap,dtype=torch.bool)
    if policy=="fixed":
        ids=torch.arange(start,start+len(cheap),device=data.device)
        return cheap,(ids.mul(budget).floor()!=ids.add(1).mul(budget).floor())
    net=network(data.device)
    net.load_state_dict(state["route_weights"])
    return cheap,net(features).flatten()>state["route_threshold"]
