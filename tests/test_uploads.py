import io
import pytest
from PIL import Image
from fastapi import HTTPException
from backend.uploads import normalize

def encoded(image,fmt,**kwargs):
    out=io.BytesIO();image.save(out,format=fmt,**kwargs);return out.getvalue()

@pytest.mark.parametrize('fmt',['JPEG','PNG','WEBP','HEIF'])
def test_formats(fmt):
    result=normalize(encoded(Image.new('RGB',(80,60),'red'),fmt))
    assert result.mode=='RGB' and result.size==(80,60)

def test_large_camera_jpeg_and_orientation():
    image=Image.new('RGB',(8000,6000),'blue')
    exif=Image.Exif();exif[274]=6
    result=normalize(encoded(image,'JPEG',exif=exif))
    assert result.size==(1536,2048)

def test_transparent_and_corrupt():
    result=normalize(encoded(Image.new('RGBA',(10,10),(0,0,0,0)),'PNG'))
    assert result.getpixel((0,0))==(255,255,255)
    with pytest.raises(HTTPException) as error:normalize(b'broken image')
    assert error.value.status_code==400

def test_normalize_endpoint(monkeypatch,tmp_path):
    from fastapi.testclient import TestClient
    from backend import main
    monkeypatch.setattr(main,'jobs',main.Jobs(tmp_path))
    with TestClient(main.app) as client:
        response=client.post('/api/images/normalize',files={'image':('wrong.jpg',encoded(Image.new('RGB',(80,60)),'HEIF'),'image/jpeg')})
        assert response.status_code==200
        assert Image.open(io.BytesIO(response.content)).format=='PNG'
        assert not main.jobs.items


def test_mpo_camera_jpeg_uses_primary_photo():
    primary=Image.new('RGB',(80,60),'red')
    auxiliary=Image.new('RGB',(80,60),'blue')
    raw=encoded(primary,'MPO',save_all=True,append_images=[auxiliary])
    assert Image.open(io.BytesIO(raw)).format=='MPO'
    result=normalize(raw)
    assert result.size==(80,60)
    r,g,b=result.getpixel((40,30))
    assert r>240 and b<15
