"""Decode by file contents and normalize camera photos for the pipeline."""
import io
import warnings
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener
from fastapi import HTTPException

register_heif_opener()
MAX_UPLOAD = 20 * 1024 * 1024
MAX_PIXELS = 80_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

def normalize(raw):
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, '이미지는 최대 20MB입니다.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise HTTPException(413, '사진은 최대 8,000만 화소까지 지원합니다.')
                if source.format not in ('JPEG', 'MPO', 'PNG', 'HEIF', 'WEBP'):
                    raise HTTPException(415, 'JPG, PNG, HEIC 또는 WebP 사진을 선택해주세요.')
                # MPO camera JPEGs may include auxiliary images; use the primary photo.
                source.seek(0)
                source.load()
                result = ImageOps.exif_transpose(source)
                result.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                if result.mode in ('RGBA', 'LA') or 'transparency' in result.info:
                    rgba = result.convert('RGBA')
                    rgb = Image.new('RGB', rgba.size, 'white')
                    rgb.paste(rgba, mask=rgba.getchannel('A'))
                    return rgb
                return result.convert('RGB')
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise HTTPException(413, '사진은 최대 8,000만 화소까지 지원합니다.') from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(400, '사진 데이터를 읽을 수 없습니다. 원본 사진을 다시 내보내서 선택해주세요.') from error
