"""Verify each pinned RicemanT image as its download completes; never approve samples."""
import hashlib,json,time
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import imagehash
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'work/additional-datasets';folder='anime-background-v1.1';base=ROOT/'data/raw/public_style'/folder
manifest=json.loads((WORK/'RicemanT.json').read_text());files=[f for f in manifest['files'] if '/.ipynb_checkpoints/' not in f['path']];images=[f for f in files if f['lfs']]
audit=[json.loads(line) for line in (WORK/'image-audit.jsonl').read_text().splitlines()];audit=[r for r in audit if r['dataset']!=folder]
errors=[];small=0;missing_caption=0;previews=[];decoded=0
for i,f in enumerate(images):
 path=base/f['path']
 while not path.exists() or path.stat().st_size!=f['size']:time.sleep(5)
 raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==f['lfs']['sha256'],f['path']
 try:
  with Image.open(path) as im:
   im.load();decoded+=1;small+=min(im.size)<384
   key=hashlib.sha256((folder+'/'+f['path']).encode()).hexdigest()[:20]
   thumb=WORK/'thumbnails'/(key+'.jpg');ImageOps.contain(im.convert('RGB'),(320,240)).save(thumb,quality=85)
   cap=path.with_name(path.stem+'_nl.txt');tag=path.with_suffix('.txt');missing_caption+=not cap.exists()
   audit.append(dict(id=key,dataset=folder,source=f['path'],width=im.width,height=im.height,phash=str(imagehash.phash(im)),sha256=f['lfs']['sha256'],thumbnail=str(thumb.relative_to(ROOT)),caption=cap.read_text() if cap.exists() else '',tags=tag.read_text() if tag.exists() else '',accepted=False,visual_review='pending'))
   if i%max(1,len(images)//40)==0 and len(previews)<40:previews.append((f['path'],ImageOps.pad(im.convert('RGB'),(240,160),color='white')))
 except Exception as e:errors.append({'file':f['path'],'error':str(e)})
 if (i+1)%250==0:
  print('Verified images',i+1,'/',len(images),flush=True)
  (WORK/'ricemant-verification-progress.json').write_text(json.dumps({'verified':i+1,'total':len(images),'decoded':decoded,'errors':len(errors)}))
for f in files:
 assert (base/f['path']).exists() and (base/f['path']).stat().st_size==f['size'],f['path']
sheet=Image.new('RGB',(1200,1480),'white');draw=ImageDraw.Draw(sheet)
for i,(name,im) in enumerate(previews):
 x=i%5*240;y=i//5*185;sheet.paste(im,(x,y));draw.text((x+3,y+162),f'{i}: '+Path(name).name[:28],fill='black')
sheet.save(WORK/(folder+'-samples.jpg'))
(WORK/(folder+'-sample-index.json')).write_text(json.dumps([n for n,im in previews],indent=2))
(WORK/'image-audit.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in audit))
summary=json.loads((WORK/'download-verification.json').read_text());summary[folder]=dict(repo=manifest['repo'],revision=manifest['revision'],files=len(files),bytes=sum(f['size'] for f in files),sha256_verified_files=len(images),images=len(images),decoded=decoded,min_side_under_384=small,decode_errors=errors,missing_natural_language_sidecars=missing_caption,status='download_verified_not_approved_for_training')
(WORK/'download-verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary[folder]),flush=True)
