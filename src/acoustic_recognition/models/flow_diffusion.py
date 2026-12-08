"""A normal-only conditional flow and diffusion model in a shared latent space."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping


class Coupling(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim//2+32,64),nn.SiLU(),nn.Linear(64,dim))

    def forward(self,x,context):
        left,right=x.chunk(2,-1)
        shift,log_scale=self.net(torch.cat((left,context),-1)).chunk(2,-1)
        log_scale=.8*log_scale.tanh()
        return torch.cat(((right-shift)*(-log_scale).exp(),left),-1),-log_scale.sum(-1)


class LatentFlowDiffusion(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.condition=nn.Sequential(nn.Linear(3*dim+13,48),nn.SiLU(),nn.Linear(48,32))
        self.couplings=nn.ModuleList(Coupling(dim) for _ in range(4))
        self.denoise=nn.Sequential(nn.Linear(dim+33,96),nn.SiLU(),nn.Linear(96,dim))

    def flow(self,x,context):
        determinant=0
        for layer in self.couplings:
            x,logdet=layer(x,context)
            determinant=determinant+logdet
        return x,determinant

    def context(self,tokens,far,delta):
        before=F.pad(tokens[:,:-1],(0,0,0,0,1,0))
        after=F.pad(tokens[:,1:],(0,0,0,0,0,1))
        return self.condition(torch.cat((before,after,delta,far),-1))

    def scores(self,tokens,far,delta,config):
        cond=self.context(tokens,far,delta)
        z,logdet=self.flow(tokens,cond)
        nll=z.square().mean(-1)*.5-logdet/z.size(-1)
        eps=torch.arange(z.size(-1),device=z.device,dtype=z.dtype).sin()
        eps=eps/eps.std()
        difference,reconstruction=0,0
        for alpha in (.30,.60,.85):
            a=torch.full_like(tokens[...,:1],alpha)
            for noise in (eps,-eps):
                noisy=math.sqrt(alpha)*tokens+math.sqrt(1-alpha)*noise
                estimate=self.denoise(torch.cat((noisy,cond,a),-1))
                clean=(noisy-math.sqrt(1-alpha)*estimate)/math.sqrt(alpha)
                transformed,_=self.flow(clean,cond)
                difference=difference+(z-transformed).square().mean(-1)
                reconstruction=reconstruction+(tokens-clean).square().mean(-1)
        if config.get("robust_tail"):
            # Sparse high-error patches and stable low-loss clips carry different evidence.
            values=torch.stack((nll,reconstruction/6,difference/6),-1).flatten(1,2)
            return .65*values.mean(1)+.35*values.topk(4,dim=1).values.mean(1)
        return torch.stack((nll,reconstruction/6,difference/6),-1).mean((1,2))


def raw_views(data,device):
    a=torch.as_tensor(data,device=device)
    clean=a[:,0,...,:768]
    delta=a[:,1,...,:768]-clean
    far=a[:,0,...,864:960].unflatten(-1,(12,8)).mean(-1)
    far=torch.cat((far,a[:,0,...,-1:]),-1)
    return clean,delta,far


def prepare(data,state,device):
    z,delta,far=raw_views(data,device)
    return (((z-state["mean"])@state["axes"]/state["scale"]).clamp(-8,8),
            ((far-state["far_mean"])/state["far_scale"]).clamp(-8,8),
            (delta@state["axes"]/state["scale"]).clamp(-6,6))


def loss(model,views,generator=None):
    z,far,delta=views
    ctx=model.context(z,far,delta)
    u,logdet=model.flow(z,ctx)
    flow=u.square().mean()*.5-logdet.mean()/z.size(-1)
    noise=torch.randn(z.shape,device=z.device,generator=generator)
    alpha=torch.rand(z[...,:1].shape,device=z.device,generator=generator)*.9+.05
    noisy=alpha.sqrt()*z+(1-alpha).sqrt()*noise
    diffusion=F.mse_loss(model.denoise(torch.cat((noisy,ctx,alpha),-1)),noise)
    return flow+diffusion


def fit(data,train,val,config,device,on_epoch,on_validate,on_train):
    torch.manual_seed(config["seed"])
    train=np.asarray(train)
    dim=config["adapter_width"]
    z,_,far=raw_views(data[train],device)
    vector=z.flatten(0,2)
    center=vector.mean(0)
    _,singular,axes=torch.pca_lowrank(vector-center,q=dim+8,center=False,niter=3)
    state=dict(mean=center,axes=axes[:,:dim],scale=(singular[:dim]/math.sqrt(len(vector))).clamp_min(.02),
               far_mean=far.mean((0,1,2)),far_scale=far.std((0,1,2)).clamp_min(.05))
    views=prepare(data,state,device)
    model=LatentFlowDiffusion(dim).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"])
    stop=EarlyStopping(config)
    history=[]
    best=math.inf
    for epoch in range(1,config["epochs"]+1):
        model.train()
        on_train(epoch)
        errors=[]
        order=train[torch.randperm(len(train)).numpy()]
        for loc in np.array_split(order,math.ceil(len(train)/config["batch_size"])):
            opt.zero_grad(set_to_none=True)
            error=loss(model,tuple(v[loc] for v in views))
            error.backward()
            opt.step()
            errors.append(error.detach())
        model.eval()
        on_validate(epoch)
        with torch.no_grad():
            rng=torch.Generator(device=device).manual_seed(config["seed"]+1)
            valid=loss(model,tuple(v[val] for v in views),rng).item()
        row=dict(epoch=epoch,train_loss=torch.stack(errors).mean().item(),validation_loss=valid,
                 learning_rate=config["learning_rate"])
        history.append(row)
        on_epoch(row)
        if valid<best:
            best=valid
            state["weights"]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            state["best_epoch"]=epoch
        if stop.reached(epoch,valid):
            break
    model.load_state_dict(state["weights"])
    with torch.no_grad():
        raw=model.scores(*(v[val] for v in views),config)
    lo,mid,hi=torch.quantile(raw,torch.tensor([.25,.5,.75],device=device),dim=0)
    state.update(median=mid,iqr=(hi-lo).clamp_min(.005))
    return {k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in state.items()},history


@torch.inference_mode()
def evidence(data,state,config,device):
    state={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in state.items()}
    model=LatentFlowDiffusion(config["adapter_width"]).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    raw=torch.cat([model.scores(*prepare(x,state,device),config) for x in np.array_split(data,max(1,len(data)//48))])
    return ((raw-state["median"])/state["iqr"]).cpu().numpy()


def predict(data,state,config,device):
    return evidence(data,state,config,device) @ np.asarray(config["score_weights"])
