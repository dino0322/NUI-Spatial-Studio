"""Create an offline candidate contact sheet with provenance and IDs."""
import html,json
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'data/raw/public_style/storybook'
rows=[json.loads(x) for x in (source/'metadata.jsonl').read_text().splitlines()]
out=ROOT/'data/review';out.mkdir(exist_ok=True)
cards=[]
for row in rows:
    path=source/row['file_name']
    if not path.exists():continue
    thumb=out/(path.stem+'.jpg')
    if not thumb.exists():
        im=ImageOps.exif_transpose(Image.open(path)).convert('RGB');im.thumbnail((256,256));im.save(thumb,quality=80)
    cards.append(f'<article><img loading="lazy" src="{thumb.name}"><h3>{html.escape(path.stem)}</h3><p>{html.escape(row["text"])}</p></article>')
(out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Storybook quality review</title><style>body{font:14px system-ui;background:#eee;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px}article{background:white;padding:12px}img{width:100%;height:220px;object-fit:contain}h3{font-size:12px}p{font-size:12px;line-height:1.5}</style><h1>Storybook candidates · visual review pending</h1><p>Check scene suitability, geometry, duplicated subjects, style consistency, and caption accuracy. This page does not automatically approve samples.</p><main>'+''.join(cards)+'</main>')
print(len(cards),'candidates:',out/'index.html')
