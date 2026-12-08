"""Verify downloaded revisions and decode samples without unpacking TAR archives."""
import hashlib,io,json,tarfile,sys
import imagehash
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'work/additional-datasets'
SPECS=[('deepghs','anime-bg'),('RicemanT','anime-background-v1.1')]

def main():
 results=json.loads((WORK/"download-verification.json").read_text()) if (WORK/"download-verification.json").exists() else {}; audit=[json.loads(line) for line in (WORK/"image-audit.jsonl").read_text().splitlines()] if (WORK/"image-audit.jsonl").exists() else []; thumbs=WORK/"thumbnails";thumbs.mkdir(exist_ok=True)
 def record(im,folder,name,caption="",tags=""):
  key=hashlib.sha256((folder+"/"+name).encode()).hexdigest()[:20]
  thumb=ImageOps.contain(im.convert("RGB"),(320,240))
  thumb.save(thumbs/(key+".jpg"),quality=85)
  audit.append(dict(id=key,dataset=folder,source=name,width=im.width,height=im.height,phash=str(imagehash.phash(im)),thumbnail=str((thumbs/(key+".jpg")).relative_to(ROOT)),caption=caption,tags=tags,accepted=False,visual_review="pending"))
 for key,folder in SPECS:
  if len(sys.argv)>1 and key not in sys.argv[1:]:continue
  audit[:]=[r for r in audit if r["dataset"]!=folder]
  manifest=json.loads((WORK/(key+'.json')).read_text());base=ROOT/'data/raw/public_style'/folder
  files=[f for f in manifest['files'] if '/.ipynb_checkpoints/' not in f['path']]
  missing=[f['path'] for f in files if not (base/f['path']).is_file() or (base/f['path']).stat().st_size!=f['size']]
  if missing:raise RuntimeError(f'{folder}: {len(missing)} missing/incomplete files; first={missing[:3]}')
  count=0
  for f in files:
   if f['lfs']:
    with (base/f['path']).open('rb') as stream:
     h=hashlib.sha256()
     for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    assert h.hexdigest()==f['lfs']['sha256'],f['path']
    count+=1
  print(folder,'hash verification passed',count,flush=True)
  previews=[];decoded=0;small=0;errors=[];names=[];caption_missing=0
  if key=='deepghs':
   for archive in sorted(base.glob('images/*.tar')):
    with tarfile.open(archive) as tf:
     members=[m for m in tf.getmembers() if m.isfile() and Path(m.name).suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
     for i,m in enumerate(members):
      try:
       with Image.open(io.BytesIO(tf.extractfile(m).read())) as im:
        im.load();decoded+=1;small+=min(im.size)<384
        record(im,folder,archive.name+"/"+m.name)
        if i%max(1,len(members)//8)==0 and len(previews)<40:
         previews.append((archive.name+'/'+m.name,ImageOps.pad(im.convert('RGB'),(240,160),color="white")))
      except Exception as e:errors.append({'file':archive.name+'/'+m.name,'error':str(e)})
     names.extend(archive.name+'/'+m.name for m in members)
  else:
   images=[base/f['path'] for f in files if Path(f['path']).suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
   for i,path in enumerate(images):
    try:
     with Image.open(path) as im:
      im.load();decoded+=1;small+=min(im.size)<384
      cap=path.with_name(path.stem+"_nl.txt");tag=path.with_suffix(".txt")
      record(im,folder,str(path.relative_to(base)),cap.read_text() if cap.exists() else "",tag.read_text() if tag.exists() else "")
      if i%max(1,len(images)//40)==0 and len(previews)<40:
       previews.append((str(path.relative_to(base)),ImageOps.pad(im.convert('RGB'),(240,160),color="white")))
     if not path.with_name(path.stem+'_nl.txt').exists():caption_missing+=1
    except Exception as e:errors.append({'file':str(path.relative_to(base)),'error':str(e)})
   names=[str(p.relative_to(base)) for p in images]
  sheet=Image.new('RGB',(1200,8*185),'white');draw=ImageDraw.Draw(sheet)
  for i,(name,im) in enumerate(previews):
   x=i%5*240;y=i//5*185;sheet.paste(im,(x,y));draw.text((x+3,y+162),f'{i}: '+Path(name).name[:28],fill='black')
  sheet.save(WORK/(folder+'-samples.jpg'))
  (WORK/(folder+'-sample-index.json')).write_text(json.dumps([n for n,im in previews],indent=2))
  results[folder]={'repo':manifest['repo'],'revision':manifest['revision'],'files':len(files),'bytes':sum(f['size'] for f in files),'sha256_verified_files':count,'images':len(names),'decoded':decoded,'min_side_under_384':small,'decode_errors':errors,'missing_natural_language_sidecars':caption_missing if key!='deepghs' else None,'status':'download_verified_not_approved_for_training'}
  (WORK/'image-audit.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in audit))
  (WORK/'download-verification.json').write_text(json.dumps(results,indent=2));print(json.dumps(results[folder]),flush=True)
if __name__=='__main__':main()
