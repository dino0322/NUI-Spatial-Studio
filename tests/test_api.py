import io
import threading
import time
from PIL import Image
from fastapi.testclient import TestClient
from backend import main

def image_bytes():
    stream=io.BytesIO();Image.new('RGB',(64,64),'green').save(stream,format='PNG');return stream.getvalue()

def test_upload_validation_and_delete(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'jobs',main.Jobs(tmp_path))
    def run(path,mode,settings,progress):
        progress('reconstructing');(path/'image.png').write_bytes(image_bytes());(path/'scene.ply').write_text('test fixture');progress('ready')
    monkeypatch.setattr(main.pipeline,'run',run)
    with TestClient(main.app) as client:
        assert client.post('/api/scenes',files={'image':('bad.png',b'not png')}).status_code==400
        result=client.post('/api/scenes',files={'image':('../../escape.png',image_bytes())})
        assert result.status_code==202
        key=result.json()['id']
        for _ in range(100):
            if client.get('/api/scenes/'+key).json()['status']=='ready':break
            time.sleep(.01)
        assert client.get('/api/scenes/'+key+'/ply').status_code==200
        assert client.get('/api/scenes/'+key+'/job.json').status_code==404
        assert client.delete('/api/scenes/'+key).json()['deleted']
        assert not (tmp_path/key).exists()
        assert client.get('/api/scenes/'+key).status_code==404

def test_cancel_at_stage_boundary(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'jobs',main.Jobs(tmp_path))
    entered=threading.Event();resume=threading.Event()
    def run(path,mode,settings,progress):
        entered.set();resume.wait(timeout=3);progress('reconstructing')
    monkeypatch.setattr(main.pipeline,'run',run)
    with TestClient(main.app) as client:
        key=client.post('/api/scenes',files={'image':('image.png',image_bytes())}).json()['id']
        assert entered.wait(timeout=3)
        assert client.delete('/api/scenes/'+key).json()['cancel_requested']
        resume.set()
        for _ in range(100):
            if client.get('/api/scenes/'+key).json()['status']=='cancelled':break
            time.sleep(.01)
        assert client.get('/api/scenes/'+key).json()['status']=='cancelled'
        assert not (tmp_path/key/'input.png').exists()


def test_completed_asset_is_preferred_without_replacing_original(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'jobs',main.Jobs(tmp_path))
    key='completed';folder=tmp_path/key;folder.mkdir()
    (folder/'scene.ply').write_bytes(b'original')
    (folder/'scene-completed.ply').write_bytes(b'completed')
    main.jobs.items[key]={'id':key,'status':'ready'}
    client=TestClient(main.app)
    assert client.get('/api/scenes/completed/ply').content==b'completed'
    assert (folder/'scene.ply').read_bytes()==b'original'
