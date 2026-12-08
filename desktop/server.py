"""Start the existing local API on an OS-assigned loopback port owned by the app."""
import os,socket,sys
from pathlib import Path
root=Path(os.environ['NUI_PROJECT_ROOT']).resolve()
sys.path.insert(0,str(root))
import uvicorn
sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
sock.bind(('127.0.0.1',0))
sock.listen(128)
print(f'NUI_DESKTOP_URL=http://127.0.0.1:{sock.getsockname()[1]}',flush=True)
config=uvicorn.Config('backend.main:app',host='127.0.0.1',port=sock.getsockname()[1],log_level='info')
uvicorn.Server(config).run(sockets=[sock])
