"""Resume pinned image downloads from local inventory with bounded HTTP concurrency."""
import os
os.environ['HF_HUB_DISABLE_XET']='1'
import json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from huggingface_hub import hf_hub_download
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'work/additional-datasets/cleanup-summary.json').exists():
 raise SystemExit('추가 데이터는 다운로드·정리 완료 상태입니다. data/candidates/additional을 사용하세요.')
m=json.loads((ROOT/'work/additional-datasets/RicemanT.json').read_text());base=ROOT/'data/raw/public_style/anime-background-v1.1'
files=[f for f in m['files'] if f['lfs'] and not ((base/f['path']).exists() and (base/f['path']).stat().st_size==f['size'])]
def fetch(f):
 for attempt in range(10):
  try:
   hf_hub_download(m['repo'],f['path'],repo_type='dataset',revision=m['revision'],local_dir=base)
   assert (base/f['path']).stat().st_size==f['size']
   return f['path']
  except Exception as e:
   if attempt==9:raise
   response=getattr(e,'response',None)
   delay=60
   if response is not None:
    try:delay=max(60,int(response.headers.get('Retry-After','60')))
    except ValueError:pass
   print('Retry',attempt+1,type(e).__name__,'wait',delay,'seconds',flush=True);time.sleep(delay)
print('Missing images',len(files),flush=True)
with ThreadPoolExecutor(max_workers=16) as pool:
 futures=[pool.submit(fetch,f) for f in files]
 for i,future in enumerate(as_completed(futures),1):
  future.result()
  if i%100==0 or i==len(files):print('Completed',i,'/',len(files),flush=True)
print('DOWNLOAD COMPLETE',flush=True)
