"""Small official ETH3D RGB+calibration+depth pilot; resumable archives."""
import concurrent.futures,hashlib,json,subprocess
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/multiview/eth3d';OUT.mkdir(parents=True,exist_ok=True)
def fetch(name):
 url='https://www.eth3d.net/data/'+name;path=OUT/name
 if not path.exists():
  subprocess.run(['curl','--fail','--location','--retry','4','--connect-timeout','30','--max-time','1800','--continue-at','-','--output',str(path)+'.part',url],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  Path(str(path)+'.part').replace(path)
 record={'file':name,'url':url,'bytes':path.stat().st_size,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(path.read_bytes()).hexdigest(),'license':'CC-BY-NC-SA-4.0','role':'pilot_only_not_training_approved'}
 print(json.dumps(record),flush=True);return record
if __name__=='__main__':
 names=[f'{scene}_dslr_{kind}.7z' for scene in ['office','terrace','meadow'] for kind in ['jpg','depth']]
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(fetch,names))
 (OUT/'downloads.json').write_text(json.dumps(records,indent=2))
