const {app,BrowserWindow,Menu,dialog,session,systemPreferences}=require('electron');
const {spawn}=require('node:child_process');
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const {sameOrigin,allowCamera}=require('./security.cjs');
let win,backend,origin='',quitting=false,logStream,backendClosed=true;
const runtime=require('./runtime.cjs').resolveRuntime(JSON.parse(fs.readFileSync(path.join(__dirname,'runtime.json'),'utf8')));
const project=process.env.NUI_PROJECT_ROOT||runtime.projectRoot;
const python=process.env.NUI_PYTHON||runtime.python;
app.setName('NUI Spatial Studio');
if(!app.requestSingleInstanceLock()){app.quit();}else{
 app.on('second-instance',()=>{if(win){if(win.isMinimized())win.restore();win.show();win.focus();}});
 app.whenReady().then(start).catch(fail);
}
function stopBackend(){if(backend&& !backendClosed){try{process.kill(-backend.pid,'SIGTERM');}catch{backend.kill('SIGTERM');}}}
function fail(error){if(quitting)return;dialog.showErrorBox('NUI Spatial Studio를 시작할 수 없습니다',`${error.message}\n\n프로젝트와 Python 환경을 확인해주세요.`);app.quit();}
async function start(){
 if(!fs.existsSync(python)||!fs.existsSync(path.join(project,'backend/main.py'))||!fs.existsSync(path.join(project,'frontend/dist/index.html')))throw Error('실행 환경 또는 앱 리소스를 찾을 수 없습니다.');
 Menu.setApplicationMenu(Menu.buildFromTemplate([
  {label:app.name,submenu:[{role:'about'},{type:'separator'},{role:'hide'},{role:'hideOthers'},{role:'unhide'},{type:'separator'},{role:'quit'}]},
  {label:'편집',submenu:[{role:'undo'},{role:'redo'},{type:'separator'},{role:'cut'},{role:'copy'},{role:'paste'},{role:'selectAll'}]},
  {label:'윈도우',submenu:[{role:'minimize'},{role:'zoom'},{role:'togglefullscreen'}]}
 ]));
 win=new BrowserWindow({width:1280,height:860,minWidth:800,minHeight:650,title:'NUI Spatial Studio',backgroundColor:'#111b17',titleBarStyle:'hiddenInset',trafficLightPosition:{x:18,y:20},show:false,webPreferences:{nodeIntegration:false,contextIsolation:true,sandbox:true,webSecurity:true,backgroundThrottling:true}});
 win.webContents.setWindowOpenHandler(()=>({action:'deny'}));
 win.webContents.on('will-navigate',(event,url)=>{if(!sameOrigin(url,origin))event.preventDefault();});
 win.webContents.on('will-attach-webview',event=>event.preventDefault());
 win.on('closed',()=>{win=null;app.quit();});
 await win.loadFile(path.join(__dirname,'loading.html'));win.show();
 const ses=session.defaultSession;
 ses.setPermissionCheckHandler((_wc,permission,requestingOrigin,details)=>permission==='media'&&sameOrigin(requestingOrigin,origin)&&details.mediaType==='video');
 ses.setPermissionRequestHandler(async(wc,permission,callback,details)=>{
  if(wc!==win?.webContents||!allowCamera(permission,details,origin)){callback(false);return;}
  try{const granted=process.platform!=='darwin'||await systemPreferences.askForMediaAccess('camera');callback(granted);}catch{callback(false);}
 });
 const logDir=path.join(project,'runs/logs');fs.mkdirSync(logDir,{recursive:true});logStream=fs.createWriteStream(path.join(logDir,'desktop-backend.log'),{flags:'a'});
 const token=crypto.randomBytes(16).toString('hex');
 backend=spawn(python,[path.join(__dirname,'server.py')],{cwd:project,detached:true,env:{...process.env,NUI_PROJECT_ROOT:project,NUI_DESKTOP_INSTANCE:token,PYTHONUNBUFFERED:'1'},stdio:['ignore','pipe','pipe']});backendClosed=false;
 backend.on('exit',code=>{backendClosed=true;if(!quitting&&origin)fail(Error(`사진 처리 서비스가 종료됐습니다 (${code}). 앱을 다시 열어주세요.`));});
 backend.stderr.pipe(logStream,{end:false});
 const address=await new Promise((resolve,reject)=>{
  let text='';const timeout=setTimeout(()=>reject(Error('사진 처리 서비스 시작 시간이 초과됐습니다.')),60000);
  backend.once('error',e=>{clearTimeout(timeout);reject(e);});
  backend.once('exit',code=>{clearTimeout(timeout);reject(Error(`사진 처리 서비스 시작 실패 (${code})`));});
  backend.stdout.on('data',chunk=>{logStream.write(chunk);text+=chunk.toString();const match=text.match(/NUI_DESKTOP_URL=(http:\/\/127\.0\.0\.1:\d+)/);if(match){clearTimeout(timeout);resolve(match[1]);}text=text.slice(-4000);});
 });
 origin=address;
 for(let n=0;n<100;n++){
  if(quitting)return;
  try{const res=await fetch(`${origin}/api/health`,{signal:AbortSignal.timeout(1500)});const h=await res.json();if(res.ok&&h.desktop_instance===token)break;if(n===99)throw Error('서비스 응답을 확인하지 못했습니다.');}catch(e){if(n===99)throw e;}
  await new Promise(r=>setTimeout(r,250));
 }
 win.webContents.on('did-finish-load',()=>{if(sameOrigin(win.webContents.getURL(),origin))win.webContents.insertCSS('header{padding-top:24px;padding-left:30px;height:112px}header::before{content:"";position:fixed;top:0;left:85px;right:0;height:30px;-webkit-app-region:drag}header button,header select{-webkit-app-region:no-drag}');});
 await win.loadURL(origin);
}
app.on('before-quit',event=>{
 if(quitting)return;quitting=true;
 if(backend&&!backendClosed){event.preventDefault();stopBackend();const timeout=setTimeout(()=>{try{process.kill(-backend.pid,'SIGKILL');}catch{}app.exit(0);},4000);backend.once('exit',()=>{clearTimeout(timeout);app.exit(0);});}
});
app.on('window-all-closed',()=>app.quit());
