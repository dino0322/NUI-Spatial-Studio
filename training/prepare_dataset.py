"""Decode, filter scene captions, deduplicate, group split and export ImageFolder.

Quality eligibility is automatic; visual review is recorded separately and never fabricated.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
import imagehash
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]
SCENE_WORDS={'room','interior','street','city','village','landscape','forest','mountain','building','cafe','kitchen','garden','river','lake','coast','house','bridge','terrace','plaza','park','library','bedroom','living room','station','alley','field','beach'}

def split_for(source_id):
    n=int(hashlib.sha256(source_id.encode()).hexdigest()[:8],16)%100
    return 'train' if n<80 else 'val' if n<90 else 'style_test'

def prepare(limit=1000):
    for manifest in (ROOT/'data/manifests').glob('*.jsonl'):
        if manifest.name not in ('train.jsonl','val.jsonl','style_test.jsonl'):
            continue
        if any(json.loads(line).get('review_version') for line in manifest.read_text().splitlines() if line.strip()):
            raise SystemExit('검수된 manifest가 있어 prepare를 중단합니다. 현재 승인 데이터는 ./train.sh full로 학습할 수 있습니다.')
    source=ROOT/'data/raw/public_style/storybook'
    metadata=source/'metadata.jsonl'
    rows=[json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    accepted=[];rejected=[];hashes=[]
    started=time.monotonic()
    print(f'Preparing {len(rows)} source rows; target={limit}',flush=True)
    for index,row in enumerate(sorted(rows,key=lambda r:r['file_name']),1):
        if index==1 or index%50==0:
            print(f'[{index}/{len(rows)}] selected={len(accepted)} rejected={len(rejected)} elapsed={time.monotonic()-started:.0f}s',flush=True)
        file=source/row['file_name']; caption=row['text']
        if not any(word in caption.lower() for word in SCENE_WORDS):
            rejected.append({'file':row['file_name'],'reason':'not_scene_caption'});continue
        try:
            with Image.open(file) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');im.load()
                if min(im.size)<384:raise ValueError('resolution_below_384')
                ph=imagehash.phash(im)
                if any(ph-prev<=6 for prev in hashes):raise ValueError('near_duplicate')
                hashes.append(ph)
                digest=hashlib.sha256(file.read_bytes()).hexdigest()
                key='storybook_'+file.stem
                split=split_for(key)
                folder=ROOT/'data/processed'/split;folder.mkdir(parents=True,exist_ok=True)
                output=folder/(key+'.jpg');im.save(output,quality=95)
                accepted.append(dict(id=key,source_id=key,split=split,image=str(output.relative_to(ROOT/'data')),
                    caption='nui_anime_style, '+caption,sha256=digest,phash=str(ph),license='apache-2.0',
                    accepted=False,visual_review='pending',selection='automatic_scene_caption_and_quality'))
                if len(accepted)>=limit:break
        except Exception as error:rejected.append({'file':row['file_name'],'reason':str(error)})
    manifests=ROOT/'data/manifests';manifests.mkdir(parents=True,exist_ok=True)
    for split in ['train','val','style_test']:
        selected=[r for r in accepted if r['split']==split]
        (manifests/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
        folder=ROOT/'data/processed'/split;folder.mkdir(parents=True,exist_ok=True)
        (folder/'metadata.jsonl').write_text(''.join(json.dumps({'file_name':Path(r['image']).name,'text':r['caption']})+'\n' for r in selected))
    report={'source_count':len(rows),'selected':len(accepted),'splits':{s:sum(r['split']==s for r in accepted) for s in ['train','val','style_test']},'rejected':rejected,'visual_review':'pending','synthetic_count':0}
    (ROOT/'docs/dataset-quality.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rejected'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=1000);args=p.parse_args();prepare(args.limit)
