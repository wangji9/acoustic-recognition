"""Compact physical priors on cached, synchronized acoustic views."""

import torch
from torch.nn import functional as F


def compress(features):
    """Separate the frozen encoder from near, far, coherence and concept measurements."""
    clean, reduced_far = features.unbind(1)
    encoder = clean[..., :768]
    acoustic = clean[..., 768:]
    near, far, real, imag = acoustic[..., :384].reshape(*acoustic.shape[:-1], 4, 96).unbind(-2)
    coherence = (real.square()+imag.square()).sqrt()
    near_level, far_level = acoustic[..., -2:].unbind(-1)

    def summarize_spectrum(x, level):
        return torch.cat((x.unflatten(-1,(12,8)).mean(-1),level[...,None]),-1)

    # These are measured proxies in modulation space, with no fault labels.
    harmonic = near.amax(-1)-near.mean(-1)
    periodic = near[...,:12].logsumexp(-1)
    modulation = near[...,12:].logsumexp(-1)-near.logsumexp(-1)
    impulse = (near[...,48:].logsumexp(-1)-near[...,:48].logsumexp(-1))
    transient = near_level.diff(dim=1,prepend=near_level[:,:1]).abs()
    concepts = torch.stack((harmonic,periodic,modulation,impulse,transient,coherence.mean(-1)),-1)
    acoustic_views = torch.cat((summarize_spectrum(near,near_level),summarize_spectrum(far,far_level),
                                concepts,coherence.unflatten(-1,(4,24)).mean(-1),real.mean(-1,keepdim=True),
                                imag.mean(-1,keepdim=True)),-1)
    far_difference = reduced_far[..., :768]-encoder
    return encoder, far_difference, acoustic_views


def mechanics(x, width, generator=None, family=None, router=None):
    """Counterfactual normal/synthetic pairs with a localized structured change."""
    n,t,b,d = x.shape
    device=x.device
    freq=torch.arange(b,device=device)[None,None,:,None]
    time=torch.arange(t,device=device)[None,:,None,None]
    center=torch.randint(b,(n,1,1,1),device=device,generator=generator)
    event=torch.randint(t,(n,1,1,1),device=device,generator=generator)
    selected=torch.randint(6,(n,1,1,1),device=device,generator=generator) if family is None else family
    proximity=(freq-center).abs()
    local=(proximity<=1).float()
    pulse=(time==event).float()
    repeating=((time-event)%2==0).float()
    band_stencils=torch.broadcast_tensors(
        pulse*local,repeating*local,(proximity==1).float()-(proximity==0).float(),
        (freq<=1).float(),pulse*.5+(freq>=b//2).float()*.5,
        (freq==((center+1)%b)).float()-(freq==center).float(),
        torch.zeros((n,t,b,1),device=device))[:6]
    masks=torch.stack(band_stencils,dim=1)
    modulation=torch.arange(13,device=device)[None,None,None,:]
    shapes=torch.stack(torch.broadcast_tensors(
        .4+modulation/13, .4+(modulation%3==0).float(), .4+((modulation%4)==1).float(),
        .3+(modulation<=2).float(), .35+modulation/10,
        torch.ones_like(modulation,dtype=x.dtype)),dim=1)
    intensity=.25+1.00*torch.rand((n,1,1,1),device=device,generator=generator)
    templates=masks*shapes*intensity[:,None]
    selected=torch.full((n,),selected,device=device) if isinstance(selected,int) else selected.flatten()
    index=torch.arange(n,device=device)
    effect=masks[index,selected]
    near=templates[index,selected]
    if router is not None:
        logits=router(x[...,:width].mean((1,2)))
        active=.65*F.one_hot(selected,6)+.35*logits.softmax(-1)
        near=(templates*active[:,:,None,None,None]).sum(1)
        effect=near.abs().amax(-1,keepdim=True)
    delta=F.pad(torch.cat((near,near*.60),dim=-1),(width,d-width-26))
    return x+delta, effect[...,0].abs()>0


def environment(x, width, generator=None):
    """Change mixed microphone response without changing the mechanical residual."""
    n,_,bands,_=x.shape
    gain=torch.randn((n,1,bands,1),device=x.device,generator=generator)*.21
    z,delta,acoustic=x.split((width,width,38),dim=-1)
    response=gain.expand(-1,x.shape[1],-1,13)
    acoustic=acoustic+F.pad(torch.cat((response*.25,response),-1),(0,12))
    return torch.cat((z+gain*delta,delta*(1+gain),acoustic),-1)
