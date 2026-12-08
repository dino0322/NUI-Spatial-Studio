"""Materialize verified keepers, then remove user-authorized rejected source payloads."""
import hashlib,json,shutil,tarfile
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'work/additional-datasets';TARGET=ROOT/'data/candidates/additional'
rows=[json.loads(s) for s in (WORK/'candidates.jsonl').read_text().splitlines()];keep=[r for r in rows if r['candidate']];drop=[r for r in rows if not r['candidate']]
assert len(rows)==18200 and len(keep)+len(drop)==len(rows)
assert len({r['id'] for r in keep})==len(keep)
assert all(r['accepted'] is False for r in rows)
roots={s:ROOT/'data/raw/public_style'/s for s in ['anime-bg','anime-background-v1.1']}
# Record the exact deletion decisions before modifying any source payload.
(WORK/'deletion-ledger.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in drop))
TARGET.mkdir(parents=True,exist_ok=True);provenance=WORK/'provenance';provenance.mkdir(exist_ok=True)
for name,base in roots.items():
 if (base/'README.md').exists():shutil.copy2(base/'README.md',provenance/(name+'-README.md'))
archives={};out=[]
try:
 for i,r in enumerate(keep):
  r=dict(r);dest=TARGET/(r['id']+Path(r['source']).suffix.lower())
  if r['dataset']=='anime-bg':
   archive,member=r['source'].split('/',1)
   if archive not in archives:archives[archive]=tarfile.open(roots['anime-bg']/'images'/archive)
   tf=archives[archive];info=tf.getmember(member);assert info.isfile()
   raw=tf.extractfile(info).read();expected=hashlib.sha256(raw).hexdigest();dest.write_bytes(raw)
  else:
   source=roots[r['dataset']]/r['source'];expected=r['sha256'];shutil.copy2(source,dest)
  actual=hashlib.sha256(dest.read_bytes()).hexdigest();assert actual==expected,r['id']
  r.update(image=str(dest.relative_to(ROOT/'data')),sha256=actual,source_payload_status='original_removed_after_verified_copy')
  out.append(r)
  if (i+1)%2000==0:print('Verified retained copies',i+1,'/',len(keep),flush=True)
finally:
 for tf in archives.values():tf.close()
assert len(out)==len(keep)
(TARGET/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
# All keeper bytes have been verified. Originals include TAR members rejected by review.
for base in roots.values():
 assert base.parent==ROOT/'data/raw/public_style' and not base.is_symlink()
 shutil.rmtree(base)
clone=WORK/'ricemant-metadata'
if clone.exists():shutil.rmtree(clone)
for r in drop:
 thumb=ROOT/r['thumbnail']
 assert thumb.parent==WORK/'thumbnails'
 thumb.unlink(missing_ok=True)
for name in ['early-anime-bg.jpg','early-ricemant.jpg','scene-candidate-detail.jpg','anime-bg-samples.jpg','anime-background-v1.1-samples.jpg']:
 (WORK/name).unlink(missing_ok=True)
# Update indexes to point at the retained copy; keep only text provenance for exclusions.
by_id={r['id']:r for r in out}
rows=[by_id.get(r['id'],dict(r,payload_deleted=True)) for r in rows]
(WORK/'candidates.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
(WORK/'candidate-index.json').write_text(json.dumps(out,ensure_ascii=False))
summary={'source_images':len(rows),'retained':len(out),'deleted_images':len(drop),'deleted_reasons':dict(Counter(r['reason'] for r in drop)),'retained_bytes':sum((ROOT/'data'/r['image']).stat().st_size for r in out),'original_archives_and_source_folders_removed':True,'rejected_thumbnails_removed':True,'training_approvals_added':0,'remaining_visual_review':'pending','output':str(TARGET)}
(WORK/'cleanup-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
