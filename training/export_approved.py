"""Export only explicitly accepted, reviewed rows; prevent cross-split source leakage."""
import argparse,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def export(paths):
    rows=[];seen={}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row=json.loads(line)
            if row.get('accepted') is not True or row.get('visual_review')!='approved':continue
            source=row['source_id'];split=row['split']
            if split not in ('train','val','style_test'):raise ValueError('Evaluation/diagnostic image cannot enter training export')
            if source in seen and seen[source]!=split:raise ValueError('Source leaks across splits: '+source)
            seen[source]=split;rows.append(row)
    if not rows:raise ValueError('No reviewed and accepted samples')
    target=ROOT/'data/approved'
    if target.exists():shutil.rmtree(target)
    for split in ['train','val','style_test']:
        folder=target/split;folder.mkdir(parents=True)
        selected=[r for r in rows if r['split']==split]
        with (folder/'metadata.jsonl').open('w') as metadata:
            for i,row in enumerate(selected):
                source=ROOT/'data'/row['image'];name=f'{i:05d}_{source.name}';shutil.copy2(source,folder/name)
                metadata.write(json.dumps({'file_name':name,'text':row['caption']})+'\n')
        (target/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in selected))
    print({'exported':len(rows),'output':str(target)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifests',nargs='+');args=p.parse_args();export(args.manifests)
