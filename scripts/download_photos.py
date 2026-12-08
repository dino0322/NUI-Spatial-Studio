"""Download 350 attributed Commons photo candidates, split before any synthesis."""
import hashlib
import json
import re
import time
from pathlib import Path
import requests
from PIL import Image,ImageOps
import imagehash
ROOT=Path(__file__).resolve().parents[1]
QUERIES=['interior room photograph','city street photograph','mountain landscape photograph','architecture building photograph','cafe interior photograph','forest landscape photograph','living room photograph']

def main():
    session=requests.Session();session.headers['User-Agent']='NUI-Spatial-Studio/0.1 (academic local dataset preparation)'
    manifest=ROOT/'data/manifests/source_photos.jsonl';manifest.parent.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(x) for x in manifest.read_text().splitlines()] if manifest.exists() else []
    seen={r['source_id'] for r in rows};hashes=[imagehash.hex_to_hash(r['phash']) for r in rows]
    errors=[]
    for offset in range(0,200,50):
        for query in QUERIES:
            params=dict(action='query',format='json',generator='search',gsrsearch=query+' filetype:bitmap',gsrnamespace=6,gsrlimit=50,gsroffset=offset,prop='imageinfo',iiprop='url|extmetadata',iiurlwidth=1024)
            response=session.get('https://commons.wikimedia.org/w/api.php',params=params,timeout=60);response.raise_for_status()
            pages=response.json().get('query',{}).get('pages',{})
            for page in sorted(pages.values(),key=lambda x:x.get('index',0)):
                key='commons_'+str(page['pageid'])
                if key in seen:continue
                info=page.get('imageinfo',[{}])[0];ext=info.get('extmetadata',{})
                license=ext.get('LicenseShortName',{}).get('value','')
                if not any(license.startswith(x) for x in ['CC BY','CC0','Public domain']):continue
                url=info.get('thumburl',info.get('url',''))
                # Only raster photographs; candidates remain subject to visual review.
                if not re.search(r'\.(jpg|jpeg|png)(?:\?|$)',url,re.I):continue
                n=len(rows);split='evaluation' if n%7==0 else ('train' if n%10<8 else 'val' if n%10==8 else 'style_test')
                directory=ROOT/'data'/('evaluation/photos' if split=='evaluation' else 'raw/source_photos');directory.mkdir(parents=True,exist_ok=True)
                dest=directory/(key+'.jpg')
                try:
                    resp=session.get(url,timeout=60);resp.raise_for_status()
                    import io
                    im=ImageOps.exif_transpose(Image.open(io.BytesIO(resp.content))).convert('RGB');im.load()
                    if min(im.size)<384:continue
                    ph=imagehash.phash(im)
                    if any(ph-h<=6 for h in hashes):continue
                    im.save(dest,quality=95)
                    row=dict(id=key,source_id=key,split=split,image=str(dest.relative_to(ROOT/'data')),title=page['title'],query=query,
                        license=license,license_url=ext.get('LicenseUrl',{}).get('value',''),author=ext.get('Artist',{}).get('value',''),
                        source_page=info.get('descriptionurl',''),download_url=url,phash=str(ph),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),visual_review='pending',accepted=False)
                    rows.append(row);seen.add(key);hashes.append(ph)
                    manifest.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
                    print(f'{len(rows)}/350 {key} {split}',flush=True)
                    if len(rows)>=350:return
                except Exception as error:
                    errors.append({'source_id':key,'error':str(error)})
                    (ROOT/'docs/photo-download-errors.json').write_text(json.dumps(errors,indent=2))
            time.sleep(.2)
    if len(rows)<350:raise RuntimeError(f'Only {len(rows)} suitable candidates downloaded')

if __name__=='__main__':main()
