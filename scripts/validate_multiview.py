"""Extract and audit the ETH3D pilot. Requires py7zr, Pillow and numpy."""
import json,os
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import py7zr
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / os.environ.get('NUI_ETH3D_DIR','data/multiview/eth3d')
OUT = BASE / 'extracted'

def main():
    for archive in sorted(BASE.glob('*.7z')):
        marker = OUT / (archive.name + '.extracted')
        if marker.exists():
            continue
        with py7zr.SevenZipFile(archive) as z:
            for entry in z.list():
                p = PurePosixPath(entry.filename)
                if p.is_absolute() or '..' in p.parts or getattr(entry, 'is_symlink', False):
                    raise ValueError(f'Unsafe archive entry: {entry.filename}')
            z.extractall(path=OUT)  # decompressor also verifies member CRCs
        marker.write_text('extracted successfully\n')
        print('Extracted', archive.name, flush=True)
    records, summaries, thumbnails = [], [], []
    for scene in sorted(p.name for p in OUT.iterdir() if p.is_dir() and (p/'dslr_calibration_jpg').exists()):
        directory = OUT / scene
        calibration = directory / 'dslr_calibration_jpg'
        cameras = {}
        for line in (calibration/'cameras.txt').read_text().splitlines():
            if not line or line.startswith('#'): continue
            fields = line.split()
            params = np.array(fields[4:], dtype=float)
            assert np.isfinite(params).all() and (params[:2] > 0).all()
            cameras[int(fields[0])] = dict(model=fields[1], width=int(fields[2]), height=int(fields[3]), params=params.tolist())
        lines = [x for x in (calibration/'images.txt').read_text().splitlines() if not x.startswith('#')]
        scene_records = []
        for i in range(0, len(lines), 2):
            fields = lines[i].split()
            if not fields: continue
            pose = np.array(fields[1:8], dtype=float)
            assert np.isfinite(pose).all() and abs(np.linalg.norm(pose[:4])-1) < 1e-4
            camera = cameras[int(fields[8])]
            name = fields[9]
            rgb = directory/'images'/name
            depth = directory/'ground_truth_depth'/name
            with Image.open(rgb) as im:
                im.load()
                assert im.size == (camera['width'], camera['height'])
                if len(scene_records) < 3:
                    thumb = ImageOps.contain(im.convert('RGB'), (320, 220))
                    thumbnails.append((scene+'/'+rgb.name, thumb))
            expected = camera['width']*camera['height']
            assert depth.stat().st_size == expected*4
            values = np.memmap(depth, dtype='<f4', mode='r', shape=(expected,))
            valid = np.isfinite(values) & (values > 0)
            assert not np.isnan(values).any() and not (values[np.isfinite(values)] <= 0).any()
            assert valid.sum() > 0
            record = dict(scene=scene, image=str(rgb.relative_to(ROOT)), depth=str(depth.relative_to(ROOT)), camera=camera,
                world_to_camera_qw_qx_qy_qz_tx_ty_tz=pose.tolist(), valid_depth_fraction=float(valid.mean()),
                depth_median=float(np.median(values[valid])), depth_format='little-endian float32; infinity = invalid',
                status='integrity_passed_requires_undistortion_and_pair_validation')
            records.append(record);scene_records.append(record)
        assert len(list((directory/'images/dslr_images').glob('*.JPG'))) == len(scene_records)
        assert len(list((directory/'ground_truth_depth/dslr_images').glob('*.JPG'))) == len(scene_records)
        summary = dict(scene=scene, images=len(scene_records), depth_maps=len(scene_records), camera_models=sorted({r['camera']['model'] for r in scene_records}),
            valid_depth_fraction_min=min(r['valid_depth_fraction'] for r in scene_records), valid_depth_fraction_mean=float(np.mean([r['valid_depth_fraction'] for r in scene_records])))
        summaries.append(summary);print(summary, flush=True)
    (BASE/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    report = dict(scenes=summaries, total_images=len(records), archives_bytes=sum(p.stat().st_size for p in BASE.glob('*.7z')),
        extracted_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
        training_approved=False, notes=['Integrity checks only; cross-view reprojection and occlusion checks still required.', 'Do not mix into existing single-image style LoRA.', 'Split by scene, never adjacent frames.', 'THIN_PRISM_FISHEYE: jointly undistort RGB/depth and update intrinsics before pinhole projection.'])
    (BASE/'validation.json').write_text(json.dumps(report, indent=2))
    sheet = Image.new('RGB', (960, 750), '#20252a'); draw=ImageDraw.Draw(sheet)
    for i,(label,thumb) in enumerate(thumbnails):
        x,y=(i%3)*320,(i//3)*250
        sheet.paste(thumb,(x,y+25));draw.text((x+5,y+5),label,fill='white')
    sheet.save(BASE/'contact-sheet.jpg', quality=90)
    print(json.dumps(report),flush=True)
if __name__ == '__main__': main()
