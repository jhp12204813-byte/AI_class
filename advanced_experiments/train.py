"""Optional CUDA reproduction in a new output directory. No training on import."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from policy import Recovery, Precision

ROOT = Path(__file__).resolve().parent

# Independent synthetic camera frames, no evaluation track or style sampling.
def batch(n, fine=False):
    def rand(*shape):
        return torch.rand(n,*(shape or (1,1,1)),device='cuda')
    u=rand()
    d=(2*rand()-1)*torch.where(u<.28,.055,.49)
    psi=(2*rand()-1)*torch.where(u<.28,.14,.95)
    k=(2*rand()-1)*.25
    # Include states close to the steering reversal and large disturbances.
    d=torch.where((u>.65)&(u<.85),(-psi*(.15+.24*psi.abs())+.18*(rand()-.5)).clamp(-.49,.49),d)
    psi=torch.where(u>=.85,(rand().round()*2-1)*(.22+.22*rand()),psi)
    d=torch.where(u>=.85,(rand().round()*2-1)*(.31+.18*rand()),d)
    if fine:
        scale=torch.where(u<.5,.18,torch.where(u<.8,.55,1.))
        d=(2*rand()-1)*.106*scale
        psi=(2*rand()-1)*.212*scale
        k=torch.where(rand()<.24,(rand().round()*2-1)*.25,k)
        k=torch.where(rand()<.24,0.,k)
    rows=torch.arange(66,device='cuda').view(1,1,66,1)
    cols=torch.arange(200,device='cuda').view(1,1,1,200)
    z=32./(rows-10).clamp_min(1)
    center=100+160*(-d/z-torch.tan(psi)+.5*k*z)
    dx=(cols-center).abs()
    road=dx<=80/z
    jitter=(rand()>.26).float()
    width=((.04+jitter*(.05*rand()-.02))*160/z).clamp(1,12)
    visible=rand(1,17,1).repeat_interleave(4,2)[:,:, :66]>.35*jitter*rand()
    lane=((dx-80/z).abs()<width)&visible
    dash=(dx<.6*width)&((2*z).floor()%2==0)&visible
    def color(rgb,s):
        return (torch.tensor(rgb,device='cuda').view(1,3,1,1)+s*jitter*(2*rand(3,1,1)-1)).clamp(0,1)
    sky=color([.55,.7,.9],.25)
    grass=color([.35,.55,.3],.25)
    x=torch.where(road,color([.42,.42,.45],.15),grass)
    x=torch.where(lane,color([.95]*3,.15),x)
    x=torch.where(dash,color([.9,.8,.2],.25),x)
    for i in range(3):
        start=14+(46*rand()).floor()
        shadow=(rows>=start)&(rows<start+4+12*rand())&(rand()<.67)
        x=x*(1-shadow*jitter*(.2+.52*rand()))
    x=torch.where(rows<14,torch.where(rows<=10,sky,grass),x)
    dark=(rand()<.24)&(jitter>0)
    light=torch.where(dark,.31+.14*rand(),1+jitter*(.7*rand()-.35))
    sigma=torch.where(dark,.09+.04*rand(),.02+.035*rand()*jitter)
    x=((x*light+sigma*torch.randn_like(x)).clamp(0,1)*255).floor()/255
    if fine: return x, torch.cat([d/.04,psi/.08,k/.2],1).flatten(1)
    return x, torch.cat([d/.25,psi/.4,k/.2],1).flatten(1)

def train(folder,cfg):
    torch.manual_seed(cfg['seed'])
    torch.backends.cudnn.allow_tf32=True
    fine=cfg.get('precision',False)
    if fine:
        combined=Precision(**cfg['head'])
        init=torch.load(folder.parent/'v28/v28.pt',map_location='cpu',weights_only=True)
        combined.encoder.load_state_dict({k[8:]:v for k,v in init.items() if k.startswith('encoder.')})
        model=combined.fine
        model.load_state_dict(init)
    else:
        model=Recovery(**cfg['head'])
    model.to('cuda',memory_format=torch.channels_last)
    action_fn=combined.fine_action if fine else model.steer
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
    steps=cfg['steps']
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,cfg['lr'],steps,pct_start=.06)

    start_time = time.monotonic()
    history = []
    stats = []
    for i in range(1, steps + 1):
        x,target=batch(cfg['batch'],fine)
        z=model.features(x.contiguous(memory_format=torch.channels_last))
        geometry=F.smooth_l1_loss(z,target,beta=.15)
        bc=F.smooth_l1_loss(action_fn(z),action_fn(target),beta=.25)
        loss=geometry+cfg['bc']*bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        stats.append(torch.stack([geometry.detach(),bc.detach(),grad]))
        if i%100==0 or i==steps:
            geo,action,gn=torch.stack(stats).mean(0).tolist()
            stats.clear()

            history.append(dict(step=i, geometry=geo, bc_loss=action, grad_norm=gn,
                                lr=sched.get_last_lr()[0], seconds=time.monotonic()-start_time))
            with (folder/'training_log.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, list(history[0]))
                writer.writeheader()
                writer.writerows(history)
    return (combined if fine else model).cpu().eval()


def export(net, folder):
    torch.save(net.state_dict(), folder / (folder.name + '.pt'))
    torch.onnx.export(net, torch.zeros(1, 3, 66, 200), str(folder / (folder.name + '.onnx')),
                      input_names=['image'], output_names=['steer'], opset_version=17,
                      dynamic_axes={'image': {0: 'batch'}}, dynamo=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='New directory, must not already exist')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('A CUDA-enabled PyTorch installation and GPU are required')
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    for name in ('v28', 'v29', 'v30'):
        folder = dest / name
        folder.mkdir()
        cfg = json.loads((ROOT / name / 'config.json').read_text())
        if name == 'v29':
            net = Recovery(**cfg['head']).eval()
            net.load_state_dict(torch.load(dest / 'v28/v28.pt', map_location='cpu', weights_only=True))
        else:
            net = train(folder, cfg)
        export(net, folder)


if __name__ == '__main__':
    main()
