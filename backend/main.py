import io
import os
import json
import queue
import shutil
import threading
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from .config import ROOT, RUNS, device
from . import pipeline

from .uploads import MAX_UPLOAD, normalize

class Cancelled(Exception):
    pass

class Jobs:
    def __init__(self, root):
        self.root = root
        self.root.mkdir(parents=True,exist_ok=True)
        self.items = {}
        self.lock = threading.RLock()
        self.queue = queue.Queue(maxsize=8)
        self.thread = None
        for file in root.glob('*/job.json'):
            item = json.loads(file.read_text())
            if item['status'] not in ('ready','failed','cancelled'):
                item.update(status='failed',error='서버 재시작으로 작업이 중단되었습니다.')
                file.write_text(json.dumps(item,ensure_ascii=False))
            self.items[item['id']] = item

    def save(self,item):
        path=self.root/item['id']/'job.json'
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(item,ensure_ascii=False,indent=2))
        tmp.replace(path)

    def get(self,key):
        with self.lock:
            if key not in self.items:
                raise HTTPException(404,'작업을 찾을 수 없습니다.')
            return self.items[key].copy()

    def create(self,image,mode,settings):
        with self.lock:
            if self.queue.full():
                raise HTTPException(429,'작업 대기열이 가득 찼습니다.')
            key=uuid.uuid4().hex
            path=self.root/key
            path.mkdir()
            image.save(path/'input.png')
            item=dict(id=key,status='queued',mode=mode,settings=settings,created_at=time.time(),cancel_requested=False,error=None)
            self.items[key]=item
            self.save(item)
            self.queue.put_nowait(key)
            return item.copy()

    def progress(self,key,status):
        with self.lock:
            item=self.items[key]
            if item['cancel_requested']:
                raise Cancelled()
            item.update(status=status,updated_at=time.time())
            self.save(item)

    def worker(self):
        while True:
            key=self.queue.get()
            if key is None:
                self.queue.task_done()
                return
            try:
                item=self.get(key)
                self.progress(key,'starting')
                pipeline.run(self.root/key,item['mode'],item['settings'],lambda s:self.progress(key,s))
            except Exception as error:
                with self.lock:
                    item=self.items[key]
                    item.update(status='cancelled' if isinstance(error,Cancelled) else 'failed',error=None if isinstance(error,Cancelled) else str(error))
                    if isinstance(error,Cancelled):
                        for file in (self.root/key).iterdir():
                            if file.name != 'job.json':
                                if file.is_dir():shutil.rmtree(file)
                                else:file.unlink()
                    self.save(item)
            finally:
                self.queue.task_done()

jobs=Jobs(RUNS)

@asynccontextmanager
async def lifespan(app):
    jobs.thread=threading.Thread(target=jobs.worker,daemon=True)
    jobs.thread.start()
    yield
    # Active model kernels complete at a safe stage boundary.
    with jobs.lock:
        for item in jobs.items.values():
            if item['status'] not in ('ready','failed','cancelled'):
                item['cancel_requested']=True
    # Never block the async shutdown loop on a full pending queue.
    try:
        jobs.queue.put_nowait(None)
    except queue.Full:
        pass

app=FastAPI(title='NUI Spatial Studio',lifespan=lifespan)

@app.get('/api/health')
def health():
    return {'desktop_instance':os.environ.get('NUI_DESKTOP_INSTANCE'),'device':device(),'models':{name:(ROOT/path).exists() for name,path in {
        'sharp':'checkpoints/sharp_2572gikvuh.pt','depth':'checkpoints/depth/model.safetensors',
        'sd15':'checkpoints/sd15/unet/diffusion_pytorch_model.safetensors',
        'controlnet':'checkpoints/controlnet-depth/diffusion_pytorch_model.safetensors',
        'style_lora':'checkpoints/style-lora/pytorch_lora_weights.safetensors'}.items()}}

@app.post('/api/images/normalize')
async def normalize_upload(image:UploadFile=File(...)):
    normalized=normalize(await image.read(MAX_UPLOAD+1))
    output=io.BytesIO()
    normalized.save(output,format='PNG')
    return Response(output.getvalue(),media_type='image/png')

@app.post('/api/scenes',status_code=202)
async def create_scene(image:UploadFile=File(...),mode:Literal['original','anime']=Form('original'),seed:int=Form(42)):
    raw=await image.read(MAX_UPLOAD+1)
    normalized=normalize(raw)
    if mode=='anime' and not (ROOT/'checkpoints/style-lora/pytorch_lora_weights.safetensors').exists():
        raise HTTPException(409,'Style LoRA 학습이 완료되지 않았습니다.')
    return jobs.create(normalized,mode,{'seed':seed})

@app.get('/api/scenes/{key}')
def get_scene(key:str):
    return jobs.get(key)

@app.delete('/api/scenes/{key}')
def delete_scene(key:str):
    with jobs.lock:
        item=jobs.get(key)
        if item['status'] in ('ready','failed','cancelled'):
            shutil.rmtree(jobs.root/key)
            del jobs.items[key]
            return {'deleted':True}
        jobs.items[key]['cancel_requested']=True
        jobs.save(jobs.items[key])
        return {'cancel_requested':True}

@app.get('/api/scenes/{key}/particles')
def particles(key:str):
    with jobs.lock:
        item=jobs.get(key)
        if item['status']!='ready':raise HTTPException(409,'작업이 아직 완료되지 않았습니다.')
        from .particles import scene_particles
        try:return scene_particles(jobs.root/key)
        except (OSError,ValueError,KeyError) as error:raise HTTPException(422,'3D 입자 데이터를 읽지 못했습니다.') from error

@app.get('/api/scenes/{key}/{asset}')
def asset(key:str,asset:str):
    names={'image':'image.png','ply':'scene.ply','camera':'camera.json','input':'input.png'}
    if asset not in names:
        raise HTTPException(404)
    item=jobs.get(key)
    if item['status']!='ready':
        raise HTTPException(409,'작업이 아직 완료되지 않았습니다.')
    path=jobs.root/key/names[asset]
    if asset=='ply' and (jobs.root/key/'scene-completed.ply').exists():path=jobs.root/key/'scene-completed.ply'
    return FileResponse(path)

if (ROOT/'frontend/dist').exists():
    app.mount('/',StaticFiles(directory=ROOT/'frontend/dist',html=True),name='frontend')
