"""Train/evaluate the scene-disjoint RGB-D residual pilot with atomic resumable checkpoints."""
import argparse,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from spatial_data import ROOT,Pairs,VERSION
from spatial_model import SpatialCompletion,losses,masked_mean
from spatial_preflight import check

def batch(data,index,device):return {k:v[None].to(device) for k,v in data[index].items()}
def evaluate(model,data,device,limit):
    model.eval();metrics=[]
    ids=np.linspace(0,len(data)-1,min(limit or len(data),len(data))).astype(int)
    with torch.no_grad():
        for i in ids:
            b=batch(data,int(i),device);rgb,depth=model(b);holes=1-b['known'];valid=holes*b['valid']
            m={}
            if holes.sum().item():
                for name,pred in [('model',rgb),('baseline',b['base_rgb'])]:m[name+'_hole_rgb_mae']=masked_mean((pred-b['target_rgb']).abs(),holes).item()
            if valid.sum().item():
                for name,pred in [('model',depth),('baseline',b['base_depth'])]:m[name+'_hole_depth_absrel']=masked_mean((pred-b['target_depth']).abs()/b['target_depth'].clamp_min(1e-3),valid).item()
            metrics.append(m)
    keys={k for m in metrics for k in m};result={k:float(np.mean([m[k] for m in metrics if k in m])) for k in keys}
    result.update(pairs_evaluated=len(ids),metric_scope='missing source projections only; per-pair mean')
    model.train();return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',default=str(ROOT/'data/multiview/pilot'));p.add_argument('--init-from');p.add_argument('--lr',type=float,default=1e-4);p.add_argument('mode',choices=['smoke','full','resume','eval']);p.add_argument('--steps',type=int);p.add_argument('--resolution',type=int);p.add_argument('--save-every',type=int,default=100);p.add_argument('--eval-every',type=int,default=100);p.add_argument('--eval-limit',type=int);p.add_argument('--checkpoint');p.add_argument('--output');p.add_argument('--allow-cpu',action='store_true');p.add_argument('--split',choices=['val','test'],default='val');a=p.parse_args()
    check(data_dir=a.data_dir);torch.set_num_threads(4)
    if a.init_from and a.mode in ['resume','eval']:raise SystemExit('--init-from is for new training, not resume/eval')
    if not 0<a.lr<1:raise SystemExit('Invalid learning rate')
    device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device=='cpu' and not a.allow_cpu:raise SystemExit('GPU not available; use macOS terminal cvmax26 or explicitly --allow-cpu.')
    if min(a.save_every,a.eval_every)<1:raise SystemExit('Intervals must be positive')
    output=Path(a.output) if a.output else ROOT/'checkpoints'/('spatial-smoke' if a.mode=='smoke' else 'spatial-completion')
    checkpoint=Path(a.checkpoint) if a.checkpoint else output/'latest.pt'
    state=None
    if a.mode in ['resume','eval']:
        if not checkpoint.is_file():raise SystemExit(f'Checkpoint missing: {checkpoint}')
        state=torch.load(checkpoint,map_location='cpu')
    size=a.resolution or (state['resolution'] if state else 128 if a.mode=='smoke' else 192)
    if size<32 or size%4:raise SystemExit('resolution must be >=32 and divisible by 4')
    steps=a.steps or (5 if a.mode=='smoke' else 1000)
    if steps<1:raise SystemExit('steps must be positive')
    signature=hashlib.sha256(b''.join((Path(a.data_dir)/f'{s}.jsonl').read_bytes() for s in ['train','val','test'])).hexdigest()
    random.seed(42);np.random.seed(42);torch.manual_seed(42);rng=np.random.default_rng(42)
    model=SpatialCompletion().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr);step=0;best=float('inf')
    if a.init_from:
        initial=torch.load(a.init_from,map_location='cpu')
        if initial['data_version']!=VERSION:raise SystemExit('Initialization model version mismatch')
        model.load_state_dict(initial['model'])
    if state:
        if state['data_version']!=VERSION or state['manifest_sha256']!=signature or state['resolution']!=size:raise SystemExit('Checkpoint/data/resolution mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);step=state['step'];best=state['best'];rng.bit_generator.state=state['rng'];torch.set_rng_state(state['torch_rng'])
    output.mkdir(parents=True,exist_ok=True)
    validation=Pairs(a.split if a.mode=='eval' else 'val',size,a.data_dir)
    limit=a.eval_limit if a.eval_limit is not None else 4 if a.mode=='smoke' else 0
    if limit<0:raise SystemExit('eval-limit must be non-negative (0=all)')
    if a.mode=='eval':
        result=evaluate(model,validation,device,limit);result.update(split=a.split,checkpoint=str(checkpoint),step=step)
        (output/f'evaluation-{a.split}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return
    if state and step>=steps:raise SystemExit(f'Checkpoint at {step}; --steps is total desired steps and must exceed {step}')
    if not state and (output/'latest.pt').exists():raise SystemExit(f'{output}/latest.pt already exists; use resume or a new --output')
    train=Pairs('train',size,a.data_dir)
    (output/'run-config.json').write_text(json.dumps(dict(vars(a),device=device,resolution=size,total_steps=steps,model='view-conditioned RGB-D residual pilot',manifest_sha256=signature,data_version=VERSION,production_applied=False),indent=2))
    print(json.dumps(dict(device=device,steps=steps,resolution=size,train_pairs=len(train),validation_pairs=len(validation),output=str(output))),flush=True)
    def save(path):
        payload=dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict(),step=step,best=best,resolution=size,manifest_sha256=signature,data_version=VERSION,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
        temporary=path.with_suffix('.tmp');torch.save(payload,temporary);os.replace(temporary,path)
    if a.init_from:
        initial_metrics=evaluate(model,validation,device,limit)
        best=initial_metrics.get('model_hole_rgb_mae',float('inf'));save(output/'best.pt')
        (output/'initial-evaluation.json').write_text(json.dumps(initial_metrics,indent=2))
        print(json.dumps({'initial_validation':initial_metrics}),flush=True)
    started=time.monotonic()
    try:
        while step<steps:
            b=batch(train,int(rng.integers(len(train))),device);optimizer.zero_grad(set_to_none=True);rgb,depth=model(b);loss=losses(rgb,depth,b)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();step+=1
            record=dict(step=step,loss=float(loss.item()),elapsed_seconds=time.monotonic()-started)
            if step%a.eval_every==0 or step==steps:
                metrics=evaluate(model,validation,device,limit);record['validation']=metrics
                score=metrics.get('model_hole_rgb_mae',float('inf'))
                if score<best:best=score;save(output/'best.pt')
            if step%a.save_every==0 or step==steps:save(output/'latest.pt')
            with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
    except KeyboardInterrupt:
        save(output/'latest.pt');print(f'Saved interrupted step {step}');raise SystemExit(130)
    result=json.loads((output/'metrics.jsonl').read_text().splitlines()[-1]);(output/'summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
