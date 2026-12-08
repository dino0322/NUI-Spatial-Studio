"""Preserve all quality-eligible candidates, without treating heuristics as visual approval."""
import hashlib,json
from pathlib import Path
from collections import Counter
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'work/additional-datasets'
class BKTree:
 def __init__(self):self.root=None
 def add(self,value,label):
  if self.root is None:self.root=[value,label,{}];return
  node=self.root
  while True:
   d=(value^node[0]).bit_count()
   if d not in node[2]:node[2][d]=[value,label,{}];return
   node=node[2][d]
 def find(self,value,limit=6):
  stack=[self.root] if self.root else []
  while stack:
   node=stack.pop();d=(value^node[0]).bit_count()
   if d<=limit:return node[1],d
   stack.extend(v for k,v in node[2].items() if d-limit<=k<=d+limit)
  return None

def main():
 if (WORK/'cleanup-summary.json').exists():
  raise SystemExit('정리 완료된 후보 목록이 있습니다. 기존 candidate-index.json 및 data/candidates/additional/manifest.jsonl을 사용하세요.')
 rows=[json.loads(s) for s in (WORK/'image-audit.jsonl').read_text().splitlines()]
 visual={(r["dataset"],r["source"]):r for r in json.loads((WORK/"sample-visual-review.json").read_text())} if (WORK/"sample-visual-review.json").exists() else {}
 sources={name:json.loads((WORK/(key+".json")).read_text()) for key,name in [("deepghs","anime-bg"),("RicemanT","anime-background-v1.1")]}
 tree=BKTree()
 for split in ['train','val','style_test']:
  for s in (ROOT/'data/manifests'/f'{split}.jsonl').read_text().splitlines():
   r=json.loads(s)
   if r.get('accepted'):tree.add(int(r['phash'],16),'existing:'+r['id'])
 results=[]
 # Prefer captioned candidates and higher resolution when duplicate variants exist.
 for r in sorted(rows,key=lambda r:(not bool(r['caption']),-r['width']*r['height'],r['id'])):
  r=dict(r);r['accepted']=False;r['visual_review']='pending'
  r['repo']=sources[r['dataset']]['repo'];r['revision']=sources[r['dataset']]['revision']
  r['provisional_split']=['train']*8+['val','style_test']
  r['provisional_split']=r['provisional_split'][int(hashlib.sha256((r['dataset']+'/'+r['source']).encode()).hexdigest()[:8],16)%10]
  if min(r['width'],r['height'])<384:
   r.update(candidate=False,reason='minimum_side_below_384');results.append(r);continue
  decision=visual.get((r['dataset'],r['source']))
  if decision:
   r['sample_visual_screen']=decision['visual_screen']
   if decision['visual_screen']=='excluded_for_scene_style_screen':
    r.update(candidate=False,reason='visual_scene_style_screen_excluded');results.append(r);continue
  near=tree.find(int(r['phash'],16))
  if near:
   r.update(candidate=False,reason='phash_distance_le_6',duplicate_of=near[0],phash_distance=near[1]);results.append(r);continue
  tree.add(int(r['phash'],16),r['id'])
  tags={t.strip() for t in r['tags'].lower().split(',')}
  r.update(candidate=True,reason='decode_resolution_and_dedup_passed_visual_review_pending',review_priority='scene_no_humans' if 'no humans' in tags else 'scene_tagged' if tags & {'scenery','landscape','wide shot','very wide shot'} else 'unclassified')
  results.append(r)
 results.sort(key=lambda r:(not r['candidate'],{'scene_no_humans':0,'scene_tagged':1,'unclassified':2}.get(r.get('review_priority'),3),r['dataset'],r['source']))
 (WORK/'candidates.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
 selected=[r for r in results if r['candidate']]
 gallery=WORK/'candidate-sheets';gallery.mkdir(exist_ok=True)
 for start in range(0,len(selected),40):
  sheet=Image.new('RGB',(1600,1000),'white');draw=ImageDraw.Draw(sheet)
  for k,r in enumerate(selected[start:start+40]):
   im=Image.open(ROOT/r['thumbnail']);im=ImageOps.contain(im,(196,170));x=k%8*200;y=k//8*200
   sheet.paste(im,(x+(196-im.width)//2,y));draw.text((x+3,y+173),f'{start+k:05d} | {r["dataset"][:8]}',fill='black')
  sheet.save(gallery/f'sheet-{start//40:03d}.jpg',quality=88)
 (WORK/'candidate-index.json').write_text(json.dumps(selected,ensure_ascii=False))
 summary={'sample_visually_screened':len(visual),'sample_scene_candidates_before_dedup':sum(r['visual_screen']=='scene_candidate' for r in visual.values()),'images_audited':len(rows),'quality_candidates':len(selected),'excluded':len(results)-len(selected),'candidate_by_dataset':dict(Counter(r['dataset'] for r in selected)),'candidate_priority':dict(Counter(r['review_priority'] for r in selected)),'excluded_reasons':dict(Counter(r['reason'] for r in results if not r['candidate'])),'new_training_approvals':0,'visual_review':'pending','quota':None,'minimum_side':384,'phash_duplicate_threshold':6}
 (WORK/'candidate-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
