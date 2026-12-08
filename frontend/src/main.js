import './style.css';
import * as THREE from 'three';
import * as GS from '@mkkellogg/gaussian-splats-3d';
import {FilesetResolver,GestureRecognizer} from '@mediapipe/tasks-vision';
import {GestureController} from './gestures.js';
import {PhotoParticles} from './effects.js';
import {PinchTransfer,cameraPoint,clamp} from './interaction.js';

document.querySelector('#app').innerHTML=`
<main id="stage">
 <video id="video" autoplay playsinline muted></video><div class="camera-shade"></div><div id="particles" aria-hidden="true"></div>
 <header><div class="brand">NUI <span>Spatial Studio</span></div><div class="top-actions"><button id="webcam">웹캠 시작</button></div></header>
 <div id="camera-empty"><span class="camera-symbol">◎</span><p>카메라 위에 펼치는 나만의 공간</p><small>웹캠을 켜고 사진을 불러오세요.<br>카메라 영상은 기기 안에서만 처리됩니다.</small></div>
 <section id="photo-card" class="glass"><div class="card-heading"><span>내 사진</span><label class="upload-label" for="upload">사진 바꾸기</label><input id="upload" type="file" accept="image/jpeg,image/png,image/heic,image/heif,image/webp,.heic,.heif" aria-label="사진 불러오기"></div><div id="photo-area"><img id="preview" alt="업로드한 사진"><label for="upload" id="upload-hint">＋<strong>여기에 사진을 띄우세요</strong><small>JPG / PNG / HEIC / WebP · 최대 20MB</small></label></div><div class="photo-bottom"><label id="style-choice" class="hidden">스타일 <select id="mode"><option value="original">원본</option><option id="anime" value="anime" disabled>애니메이션</option></select></label><span id="ready-badge" class="hidden">✓ 준비 완료</span></div></section>
 <section id="field"><div class="field-heading"><span>나의 공간</span><span id="field-state">생성 대기</span></div><div id="field-area"><div id="field-empty"><span>✧</span><p>사진을 집어 이곳으로 옮기면<br>공간이 펼쳐집니다</p></div><div id="gaussian" class="hidden"></div></div><div class="field-controls"><button id="reset" class="hidden" disabled>처음으로</button></div></section>
 <div id="hand-cursor" class="hidden"><i></i><span>PINCH</span></div>
 <div id="completion" class="hidden" role="status" aria-live="polite"><div class="completion-card"><svg viewBox="0 0 100 100" aria-hidden="true"><path class="scan-frame" d="M32 12H23Q12 12 12 23V32 M68 12H77Q88 12 88 23V32 M88 68V77Q88 88 77 88H68 M32 88H23Q12 88 12 77V68"/><circle class="scan-ring" cx="50" cy="50" r="27"/><path class="complete-check" d="M32 50L45 63L70 36"/></svg><strong id="completion-title"></strong><span id="completion-detail"></span><div id="generation-progress" class="generation-progress indeterminate" role="progressbar" aria-label="공간 생성 진행" aria-valuemin="0" aria-valuemax="100"><i></i></div></div></div>
 <footer class="glass"><div class="guidance"><p id="status" role="status">사진을 불러오면 공간을 준비해드릴게요.</p><small id="gesture">사진을 집어 오른쪽 공간으로 옮겨보세요.</small></div><div class="context-actions"><button id="generate" class="hidden" disabled>다시 시도</button><button id="cancel" class="hidden" disabled>취소</button><details id="more" class="hidden"><summary aria-label="추가 작업" title="추가 작업">•••</summary><div class="more-menu"><button id="quality" disabled>선명하게 보기</button><a id="download" class="hidden" download="scene.ply">3D 파일 저장</a><button id="delete" disabled>사진 삭제</button></div></details></div></footer>
</main>`;
const $=id=>document.getElementById(id),stage=$('stage'),transfer=new PinchTransfer(),particles=new PhotoParticles($('particles'));
const navigation=new GestureController();
let navigationIdentity='',lastHandSeen=0,fistSince=null,placementLocked=false,placementTimer;
let gaussianPrepared=false,lastGaussianRender=0;
let normalizedFile=null;
let job=null,busy=false,ready=false,previewUrl=null,revision=0,completionTimer,stream=null,recognizer=null,starting=false,lastVideo=-1,lastInference=0,lastFrame=performance.now(),lastRender=0,drag=null,keyHeld=false,gaussian=null,gRenderer=null,gCamera=null,cameraMeta=null,qualityLoading=false,manualHeld=false,cancelRequested=false;
const status=(text,error=false)=>{$('status').textContent=text;$('status').classList.toggle('error',error);};
async function request(url,options){const r=await fetch(url,options);const d=await r.json();if(!r.ok)throw Error(d.detail||r.statusText);return d;}
function generationProgress(value=null){const bar=$('generation-progress');bar.classList.toggle('indeterminate',value===null);if(value===null){bar.removeAttribute('aria-valuenow');bar.style.removeProperty('--progress');}else{const amount=Math.max(0,Math.min(100,value));bar.setAttribute('aria-valuenow',String(Math.round(amount)));bar.style.setProperty('--progress',`${amount}%`);}}
function completion(state,detail=''){generationProgress(state==='ready'?100:null);clearTimeout(completionTimer);$('completion').className=state==='idle'?'hidden':state==='ready'?'success':'';$('completion-title').textContent=state==='ready'?'공간 준비 완료':'사진을 공간으로';$('completion-detail').textContent=detail;if(state==='ready')completionTimer=setTimeout(()=>$('completion').classList.add('hidden'),1800);}
function rect(el){const r=el.getBoundingClientRect(),s=stage.getBoundingClientRect();return {left:r.left-s.left,top:r.top-s.top,width:r.width,height:r.height};}
function sourceRect(){const r=rect($('photo-area')),im=$('preview'),a=(im.naturalWidth||4)/(im.naturalHeight||3);const w=Math.min(r.width,r.height*a),h=w/a;return {left:r.left+(r.width-w)/2,top:r.top+(r.height-h)/2,width:w,height:h};}
function layout(){particles.resize();particles.layout(sourceRect(),rect($('field-area')));if(gRenderer&&gCamera){const r=rect($('gaussian'));if(r.width>0&&r.height>0){gRenderer.setSize(r.width,r.height);gCamera.aspect=r.width/r.height;fitGaussianCamera();}}}
new ResizeObserver(layout).observe(stage);
let fieldUpgradeTimer;
function updateState(state){clearTimeout(fieldUpgradeTimer);if(state==='field'){const version=revision;fieldUpgradeTimer=setTimeout(()=>{if(version===revision&&ready&&transfer.state==='field'&&!qualityLoading&&$('gaussian').classList.contains('hidden'))$('quality').click();},700);}stage.dataset.transfer=state;requestAnimationFrame(layout);$('field-state').textContent=state==='field'?'':state==='held'?'이곳에 놓으세요':ready?'준비 완료':'';$('field-empty').classList.toggle('hidden',state==='field');$('reset').classList.toggle('hidden',!ready||state==='photo');$('quality').disabled=!ready||state!=='field';$('quality').classList.toggle('hidden',!ready||state!=='field');if(ready&&!busy){status(state==='held'?'핀치를 유지한 채 오른쪽 공간으로 옮기세요.':state==='field'?'나만의 공간이 펼쳐졌어요.':'준비됐어요. 사진을 집어보세요.');if(!stream)$('gesture').textContent=state==='field'?'드래그해서 둘러보고, 휠로 가까이 다가가세요.':'사진을 누른 채 오른쪽 공간으로 옮겨보세요.';}}

function gather(point,manual=true){if(!ready||busy)return;manualHeld=manual;hideGaussian();transfer.state='held';particles.transition('held',point);updateState('held');}
function insideField(point){const r=rect($('field-area'));return point.x>=r.left&&point.x<=r.left+r.width&&point.y>=r.top&&point.y<=r.top+r.height;}
function placeField(){if(!ready)return;manualHeld=false;transfer.state=transfer.origin='field';transfer.armed=false;placementLocked=true;navigation.reset();particles.transition('field');updateState('field');$('field-area').classList.add('placement-confirmed');clearTimeout(placementTimer);placementTimer=setTimeout(()=>$('field-area').classList.remove('placement-confirmed'),1600);}
function release(){if(!ready||transfer.state!=='held')return;manualHeld=false;transfer.state=transfer.origin='field';particles.transition('field');updateState('field');}
function cancelTransfer(){manualHeld=false;transfer.cancel();particles.transition(transfer.state);updateState(transfer.state);$('hand-cursor').classList.add('hidden');}
function hideGaussian(){$('gaussian').classList.add('hidden');$('quality').textContent='선명하게 보기';$('particles').style.opacity='1';}
async function disposeGaussian(){gaussianPrepared=false;$('gaussian').classList.remove('warming');const old=gaussian;gaussian=null;if(old)await old.dispose();if(gRenderer){gRenderer.dispose();gRenderer.domElement.remove();}gRenderer=gCamera=null;hideGaussian();}
function resetPhoto(){placementLocked=false;$('field-area').classList.remove('placement-confirmed');navigation.reset();navigationIdentity='';manualHeld=false;hideGaussian();transfer.reset();particles.reset();updateState('photo');}
function invalidate(){placementLocked=false;clearTimeout(placementTimer);$('field-area').classList.remove('placement-confirmed');revision++;ready=false;transfer.reset();particles.clear();updateState('photo');$('reset').disabled=$('quality').disabled=true;$('ready-badge').classList.add('hidden');$('download').classList.add('hidden');completion('idle');return disposeGaussian();}
async function setPreview(url){$('preview').src=url;await $('preview').decode();$('upload-hint').classList.add('hidden');$('preview').classList.add('loaded');stage.classList.add('has-photo');layout();}
async function showScene(id){const version=revision;const data=await request(`/api/scenes/${id}/particles`);if(version!==revision)return;
 await setPreview(`/api/scenes/${id}/input`);if(version!==revision)return;const styled=new Image();styled.src=`/api/scenes/${id}/image`;await styled.decode();if(version!==revision)return;cameraMeta=data.camera;particles.load(data,styled);layout();completion('processing','부드러운 전환을 준비하고 있어요');await prepareGaussian(id);if(version!==revision)return;ready=true;transfer.reset();updateState('photo');$('reset').disabled=false;$('more').classList.remove('hidden');$('ready-badge').classList.remove('hidden');$('download').href=`/api/scenes/${id}/ply`;$('download').classList.remove('hidden');completion('ready','사진 위에서 핀치해 입자를 모아보세요');status('준비됐어요. 사진을 집어보세요.');$('gesture').textContent='사진을 집어 오른쪽 공간으로 옮기세요 · 마우스로 끌어도 됩니다.';}
$('upload').onchange=async()=>{const file=$('upload').files[0];if(!file)return;try{await invalidate();if(previewUrl)URL.revokeObjectURL(previewUrl);normalizedFile=null;status('사진을 변환하고 있어요.');$('upload').disabled=true;if(file.size>20*1024*1024)throw Error('이미지는 최대 20MB입니다.');const form=new FormData();form.append('image',file);const response=await fetch('/api/images/normalize',{method:'POST',body:form});if(!response.ok){const error=await response.json();throw Error(error.detail||'사진 변환 실패');}normalizedFile=new File([await response.blob()],'photo.png',{type:'image/png'});previewUrl=URL.createObjectURL(normalizedFile);await setPreview(previewUrl);$('generate').disabled=false;await generateScene();}catch(e){$('generate').disabled=true;status('사진을 읽지 못했습니다: '+e.message,true);}finally{$('upload').disabled=false;}};
async function generateScene(){if(busy||!$('upload').files[0])return;busy=true;cancelRequested=false;job=null;$('more').classList.add('hidden');$('generate').classList.add('hidden');await invalidate();$('upload').disabled=$('generate').disabled=$('delete').disabled=true;$('cancel').disabled=false;$('cancel').classList.remove('hidden');completion('processing','사진 업로드 중');
 try{const form=new FormData();form.append('image',normalizedFile||$('upload').files[0]);form.append('mode',$('mode').value);form.append('seed','42');const result=await request('/api/scenes',{method:'POST',body:form});job=result.id;if(cancelRequested){const cancelled=await request(`/api/scenes/${job}`,{method:'DELETE'});if(cancelled.deleted){job=null;completion('idle');status('생성을 취소했습니다.');$('generate').classList.remove('hidden');return;}}
  const labels={queued:'대기 중',starting:'사진을 살펴보고 있어요',depth:'공간을 살펴보고 있어요',stylizing:'스타일을 입히고 있어요',reconstructing:'공간을 만들고 있어요',completing:'가려진 공간을 상상하고 있어요',completion_depth:'새 공간의 깊이를 맞추고 있어요',completion_coverage:'남은 빈 공간을 확인하고 있어요',completion_consistency:'원본 사진과 어울리는지 확인하고 있어요'};
  for(;;){if(cancelRequested&&!job){completion('idle');status('생성을 취소했습니다.');$('generate').classList.remove('hidden');break;}const item=await request(`/api/scenes/${job}`);if(item.status==='ready'&&cancelRequested){await request(`/api/scenes/${job}`,{method:'DELETE'});job=null;completion('idle');status('생성을 취소했습니다.');break;}if(item.status==='ready'){completion('processing','3D 필드 준비 중');await showScene(job);break;}if(item.status==='failed')throw Error(item.error);if(item.status==='cancelled'){completion('idle');status('생성을 취소했습니다.');$('generate').classList.remove('hidden');break;}const completionStep=/^completing_(\d+)_(\d+)$/.exec(item.status);const label=completionStep?'주변 공간을 채우고 있어요':labels[item.status]||item.status;if(completionStep)generationProgress((Number(completionStep[1])-1)/Number(completionStep[2])*100);status(label);$('completion-detail').textContent=label;await new Promise(r=>setTimeout(r,1200));}
 }catch(e){completion('idle');status(cancelRequested?'생성을 취소했습니다.':e.message,!cancelRequested);$('generate').classList.remove('hidden');}finally{busy=false;$('upload').disabled=false;$('generate').disabled=!$('upload').files.length;$('cancel').disabled=true;$('cancel').classList.add('hidden');$('delete').disabled=!job;$('more').classList.toggle('hidden',!job);}}
$('generate').onclick=generateScene;
$('cancel').onclick=async()=>{cancelRequested=true;$('cancel').disabled=true;try{if(job){const result=await request(`/api/scenes/${job}`,{method:'DELETE'});if(result.deleted)job=null;status('현재 생성 단계가 끝나면 취소합니다.');}}catch(e){status(e.message,true);}};
$('delete').onclick=async()=>{try{if(job){await request(`/api/scenes/${job}`,{method:'DELETE'});await invalidate();job=null;$('delete').disabled=true;$('more').classList.add('hidden');$('upload').value='';$('preview').removeAttribute('src');$('preview').classList.remove('loaded');$('upload-hint').classList.remove('hidden');stage.classList.remove('has-photo');if(previewUrl){URL.revokeObjectURL(previewUrl);previewUrl=null;}status('사진을 삭제했습니다.');}}catch(e){status(e.message,true);}};
$('reset').onclick=resetPhoto;
$('photo-area').onpointerdown=e=>{if(!ready)return;e.preventDefault();transfer.origin=transfer.state;$('photo-area').setPointerCapture(e.pointerId);gather({x:e.clientX-stage.getBoundingClientRect().left,y:e.clientY-stage.getBoundingClientRect().top});};
$('photo-area').onpointermove=e=>{if(transfer.state==='held'&&e.buttons){particles.pointer={x:e.clientX-stage.getBoundingClientRect().left,y:e.clientY-stage.getBoundingClientRect().top};if(insideField(particles.pointer))placeField();}};
$('photo-area').onpointerup=release;$('photo-area').onpointercancel=cancelTransfer;
$('field-area').onpointerdown=e=>{if(transfer.state==='field'){drag={x:e.clientX,y:e.clientY};$('field-area').setPointerCapture(e.pointerId);}};
$('field-area').onpointermove=e=>{if(drag){particles.yaw=clamp(particles.yaw+(e.clientX-drag.x)*.003,-.45,.45);particles.pitch=clamp(particles.pitch+(e.clientY-drag.y)*.003,-.45,.45);drag={x:e.clientX,y:e.clientY};updateGaussianCamera();}};
$('field-area').onpointerup=$('field-area').onpointercancel=()=>{drag=null;};
$('field-area').addEventListener('wheel',e=>{if(!ready)return;e.preventDefault();particles.zoom=clamp(particles.zoom-e.deltaY*.0005,.6,1.6);updateGaussianCamera();},{passive:false});
window.addEventListener('keydown',e=>{if(/INPUT|SELECT|BUTTON/.test(e.target.tagName))return;if(e.code==='Space'&&ready&&!keyHeld){e.preventDefault();keyHeld=true;transfer.origin=transfer.state;const r=sourceRect();gather({x:r.left+r.width/2,y:r.top+r.height/2});}});
window.addEventListener('keyup',e=>{if(e.code==='Space'&&keyHeld){e.preventDefault();keyHeld=false;release();}});
window.addEventListener('blur',()=>{keyHeld=false;drag=null;cancelTransfer();});
function fitGaussianCamera(){if(!gCamera||!cameraMeta)return;const vertical=Math.tan(cameraMeta.fov_y*Math.PI/360),sourceAspect=cameraMeta.width/cameraMeta.height;gCamera.fov=2*Math.atan(vertical*Math.min(1,sourceAspect/gCamera.aspect)/1.04)*180/Math.PI;gCamera.updateProjectionMatrix();}
function updateGaussianCamera(){if(!gCamera)return;const d=cameraMeta.median_depth;gCamera.position.set(Math.sin(particles.yaw)*d,Math.sin(particles.pitch)*d,(particles.zoom-1)*d);fitGaussianCamera();gCamera.up.set(0,-1,0);gCamera.lookAt(0,0,d);gCamera.updateMatrixWorld();}
const nextPaint=()=>new Promise(resolve=>requestAnimationFrame(resolve));
async function prepareGaussian(id){
 if(gaussianPrepared)return;
 const root=$('gaussian');root.classList.add('warming');
 try{
  gRenderer=new THREE.WebGLRenderer({alpha:true,antialias:false});gRenderer.setPixelRatio(1);gRenderer.setSize(root.clientWidth,root.clientHeight);root.append(gRenderer.domElement);
  gCamera=new THREE.PerspectiveCamera(cameraMeta.fov_y,root.clientWidth/root.clientHeight,.01,1000);updateGaussianCamera();
  gaussian=new GS.Viewer({rootElement:root,renderer:gRenderer,camera:gCamera,selfDrivenMode:false,useBuiltInControls:false,sharedMemoryForWorkers:false,gpuAcceleratedSort:false,sphericalHarmonicsDegree:0});
  await gaussian.addSplatScene(`/api/scenes/${id}/ply`,{format:GS.SceneFormat.Ply,showLoadingUI:false,splatAlphaRemovalThreshold:5});
  // Compile shaders, upload textures, and finish the first depth sort before enabling pinch.
  gaussian.update();if(gaussian.sortPromise)await gaussian.sortPromise;
  gaussian.render();await nextPaint();gaussian.update();gaussian.render();await nextPaint();
  gaussianPrepared=true;
 }catch(error){await disposeGaussian();throw error;}
 finally{root.classList.remove('warming');root.classList.add('hidden');}
}
$('quality').onclick=async()=>{
 if(qualityLoading||!ready)return;
 if(!$('gaussian').classList.contains('hidden')){hideGaussian();return;}
 if(!gaussianPrepared){status('공간을 아직 준비하고 있습니다.');return;}
 $('gaussian').classList.remove('hidden');layout();updateGaussianCamera();
 $('particles').style.opacity='0';$('quality').textContent='입자로 보기';
};
function stopWebcam(){stream?.getTracks().forEach(t=>t.stop());stream=null;$('video').srcObject=null;stage.classList.remove('camera-on');lastVideo=-1;cancelTransfer();$('webcam').textContent='웹캠 시작';$('gesture').textContent='카메라 꺼짐 · 사진을 마우스로 집었다 놓거나 Space를 사용하세요';}
$('webcam').onclick=async()=>{if(stream){stopWebcam();return;}if(starting)return;starting=true;$('webcam').disabled=true;
 try{stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720},facingMode:'user'},audio:false});$('video').srcObject=stream;await $('video').play();stage.classList.add('camera-on');$('webcam').textContent='웹캠 끄기';$('gesture').textContent='손 인식 모델 준비 중…';
  if(!recognizer){const vision=await FilesetResolver.forVisionTasks('/mediapipe/wasm');recognizer=await GestureRecognizer.createFromOptions(vision,{baseOptions:{modelAssetPath:'/mediapipe/gesture_recognizer.task',delegate:'GPU'},runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:.65,minHandPresenceConfidence:.65,minTrackingConfidence:.65,cannedGesturesClassifierOptions:{scoreThreshold:.8}});}
  stream.getVideoTracks()[0].addEventListener('ended',stopWebcam,{once:true});
 }catch(e){stopWebcam();status(`웹캠: ${e.message}`,true);}finally{starting=false;$('webcam').disabled=false;}};
function track(now){if(manualHeld)return;const v=$('video');if(!stream||!recognizer||v.readyState<2)return;if(now-lastInference<65)return;
 if(v.currentTime===lastVideo){if(now-lastInference>600){cancelTransfer();navigation.reset();}return;}lastVideo=v.currentTime;lastInference=now;
 const r=recognizer.recognizeForVideo(v,now),h=r.landmarks[0];if(!h){navigation.reset();navigationIdentity='';fistSince=null;if(now-lastHandSeen>300){transfer.update({ratio:null,identity:null,now,ready});cancelTransfer();$('gesture').textContent='손 추적 대기 · 사진 위에 손끝을 올려주세요';}return;}lastHandSeen=now;
 if(transfer.state==='field'&&ready&&!busy){
  if(placementLocked){const scale=Math.max(Math.hypot(h[5].x-h[17].x,h[5].y-h[17].y),1e-6);if(Math.hypot(h[4].x-h[8].x,h[4].y-h[8].y)/scale>.6)placementLocked=false;navigation.reset();$('gesture').textContent='✓ 공간에 놓았어요 · 손가락을 펴면 회전 조작을 시작합니다';return;}
  // Keep hand identity stable when MediaPipe changes result ordering.
  const ordered=r.landmarks.map((hand,i)=>({hand,id:r.handedness[i]?.[0]?.categoryName||'hand'})).sort((a,b)=>a.id.localeCompare(b.id)||a.hand[0].x-b.hand[0].x);
  const identity=ordered.map(item=>item.id).join(',');
  if(identity!==navigationIdentity){navigation.reset();navigationIdentity=identity;}
  const motion=navigation.update(ordered.map(item=>item.hand),{now,aspect:v.videoWidth/v.videoHeight});
  particles.yaw=clamp(particles.yaw-motion.dx*2.5,-.45,.45);
  particles.pitch=clamp(particles.pitch+motion.dy*2.5,-.45,.45);
  particles.zoom=clamp(particles.zoom+motion.dolly,.6,1.6);
  updateGaussianCamera();$('hand-cursor').classList.add('hidden');
  $('gesture').textContent=motion.state;return;
 }
 navigation.reset();navigationIdentity='';
 // A single misclassified pinch must not cancel the unfolding action.
 if(r.gestures[0]?.[0]?.categoryName==='Closed_Fist'&&r.gestures[0][0].score>=.8){
  fistSince??=now;if(now-fistSince>500){cancelTransfer();$('gesture').textContent='주먹 · 이동 정지';return;}
 }else fistSince=null;
 const scale=Math.max(Math.hypot(h[5].x-h[17].x,h[5].y-h[17].y),1e-6),ratio=Math.hypot(h[4].x-h[8].x,h[4].y-h[8].y)/scale;
 const point=cameraPoint({x:(h[4].x+h[8].x)/2,y:(h[4].y+h[8].y)/2},v.videoWidth,v.videoHeight,stage.clientWidth,stage.clientHeight);
 const cursor=$('hand-cursor');cursor.classList.remove('hidden');cursor.style.transform=`translate(${point.x}px,${point.y}px)`;cursor.classList.toggle('pinched',ratio<.5);
 const target=transfer.state==='field'?rect($('field-area')):sourceRect();const hit=point.x>=target.left-24&&point.x<=target.left+target.width+24&&point.y>=target.top-24&&point.y<=target.top+target.height+24;
 const old=transfer.state;const event=transfer.update({ratio,point,identity:r.handedness[0]?.[0]?.categoryName||'hand',now,hit,destinationHit:insideField(point),ready:ready&&!busy});
 if(event?.type==='place')placeField();if(event?.type==='gather')gather(point,false);if(event?.type==='release'){particles.transition('field');updateState('field');}if(old==='held'&&transfer.state!=='held'&&!event){particles.transition(transfer.state);updateState(transfer.state);}
 $('gesture').textContent=transfer.state==='held'?'핀치를 유지하고 오른쪽 공간 안으로 옮기세요':hit?'엄지와 검지를 모아 사진을 집으세요':'사진 또는 펼쳐진 필드 위로 손끝을 이동하세요';
}
function frame(){requestAnimationFrame(frame);const now=performance.now(),dt=Math.min((now-lastFrame)/1000,.1);lastFrame=now;if(document.hidden){cancelTransfer();return;}try{track(now);}catch(e){stopWebcam();status(e.message,true);}if(now-lastRender>=16){if($('particles').style.opacity!=='0')particles.update(Math.min((now-lastRender)/1000,.05),now);if(gaussian&&!$('gaussian').classList.contains('hidden')&&now-lastGaussianRender>=33){gaussian.update();gaussian.render();lastGaussianRender=now;}lastRender=now;}}
$('mode').onchange=()=>{if($('upload').files.length&&!busy)generateScene();};
$('more').addEventListener('click',e=>{if(e.target.closest('button,a'))$('more').open=false;});
layout();updateState('photo');frame();
request('/api/health').then(h=>{if(h.models.style_lora){$('anime').disabled=false;$('style-choice').classList.remove('hidden');}}).catch(e=>status('서버 연결 실패: '+e.message,true));
const savedJob=new URLSearchParams(location.search).get('scene');if(savedJob&&/^[a-zA-Z0-9_-]+$/.test(savedJob)){busy=true;$('upload').disabled=true;completion('processing','저장된 공간 불러오는 중');request(`/api/scenes/${savedJob}`).then(async item=>{if(item.status!=='ready')throw Error('완료된 장면이 아닙니다.');job=savedJob;await showScene(job);$('delete').disabled=false;}).catch(e=>{completion('idle');status(e.message,true);}).finally(()=>{busy=false;$('upload').disabled=false;});}
window.addEventListener('beforeunload',()=>{stopWebcam();recognizer?.close();});
