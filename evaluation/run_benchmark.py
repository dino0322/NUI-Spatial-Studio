"""B0/B1/P0, same photos/settings; failures remain in the denominator."""
import argparse
import json
import time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from PIL import Image
from backend.pipeline import depth_image,stylize,reconstruct
from evaluation.evaluate_style import compare_images,independent_depth
from evaluation.evaluate_depth import compare_depth

def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=50);p.add_argument('--split',choices=['val','evaluation'],default='evaluation');p.add_argument('--ids',nargs='*');p.add_argument('--skip-3d',action='store_true');p.add_argument('--output',type=Path,default=ROOT/'runs/benchmark');args=p.parse_args()
    if not (ROOT/'checkpoints/style-lora/pytorch_lora_weights.safetensors').exists():raise SystemExit('Train the shared Style LoRA first.')
    rows=[json.loads(l) for l in (ROOT/'data/manifests/source_photos.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['split']==args.split and (not args.ids or r['id'] in args.ids)][:args.limit]
    if not rows:raise SystemExit('No matching source photos')
    settings={'seed':42,'strength':.45,'steps':30,'control_scale':.85,'lora_scale':.8,'prompt':'nui_anime_style, Storybook Anime Style, detailed environment, soft colors'}
    results=[];out=args.output;out.mkdir(parents=True,exist_ok=True)
    for row in rows:
        source=Image.open(ROOT/'data'/row['image']).convert('RGB');source.thumbnail((512,512));source=source.resize(tuple(max(8,round(x/8)*8) for x in source.size))
        preparation_error=None
        try:depth=depth_image(source);reference=independent_depth(source)
        except Exception as e:preparation_error=e
        for variant in ['B0','B1','P0']:
            dest=out/row['id']/variant;dest.mkdir(parents=True,exist_ok=True)
            start=time.perf_counter();record={'source_id':row['source_id'],'split':args.split,'variant':variant,'settings':settings,'success':False}
            try:
                if preparation_error:raise preparation_error
                styled=stylize(source,depth,settings,variant);styled.save(dest/'image.png');source.save(dest/'input.png')
                if not args.skip_3d:reconstruct(dest/'image.png',dest)
                record.update(compare_images(source,styled),depth=compare_depth(reference,independent_depth(styled)),depth_evaluator='Intel/dpt-hybrid-midas',ply_bytes=None if args.skip_3d else (dest/'scene.ply').stat().st_size,success=True)
            except Exception as e:record['error']=str(e)
            record['seconds']=time.perf_counter()-start
            record['reconstruction_tested']=not args.skip_3d
            print(row['id'],variant,'success' if record['success'] else record.get('error'),flush=True)
            record['multiview_metrics']=None;record['multiview_note']='Not implemented: visibility-aware correspondence and calibrated renders required.'
            (dest/'metrics.json').write_text(json.dumps(record,indent=2));results.append(record)
            (out/'results.json').write_text(json.dumps(results,indent=2))
    summary={'attempted':len(results),'successes':sum(x['success'] for x in results),'photos':len(rows),'split':args.split,'reconstruction_tested':not args.skip_3d}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)

if __name__=='__main__':main()
