// Existing MediaPipe landmarks only; no trained gesture classifier is required.
export const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const distance=(a,b,aspect=1)=>Math.hypot((a.x-b.x)*aspect,a.y-b.y);
export class GestureController {
  constructor(){this.reset();}
  reset(){this.pinches=[false,false];this.relaxed=[false,false];this.previous=null;this.smooth=null;this.span=null;this.spanAnchor=null;this.zooming=false;this.lastTime=null;}
  update(hands,{now,aspect=1}={}){
    const idle=state=>({dx:0,dy:0,dolly:0,state});
    const valid=hands.slice(0,2).every(h=>[4,5,8,17].every(i=>Number.isFinite(h[i]?.x)&&Number.isFinite(h[i]?.y)));
    if(!hands.length||!valid){this.reset();return idle('손 추적 대기');}
    aspect=Number.isFinite(aspect)&&aspect>0?aspect:1;
    const time=Number.isFinite(now)?now:(this.lastTime??0)+65;
    if(this.lastTime!==null&&(time-this.lastTime>300||time<=this.lastTime))this.reset();
    const dt=clamp((time-(this.lastTime??time-65))/1000,.001,.15);this.lastTime=time;
    const alpha=1-Math.exp(-dt/.09);
    const points=hands.slice(0,2).map((h,i)=>{
      const scale=Math.max(distance(h[5],h[17],aspect),1e-6);
      const ratio=distance(h[4],h[8],aspect)/scale;
      this.pinches[i]=ratio<(this.pinches[i]?.55:.45);
      // A comfortable, slightly open pinch. Opening wider is a deliberate release.
      this.relaxed[i]=ratio<(this.relaxed[i]?.95:.75);
      return {x:(h[4].x+h[8].x)/2,y:(h[4].y+h[8].y)/2};
    });
    if(hands.length<2){this.pinches[1]=false;this.relaxed[1]=false;}
    if(points.length===2&&this.relaxed.every(Boolean)){
      const span=distance(points[0],points[1],aspect);
      this.previous=null;this.smooth=null;
      if(span<.12){this.zooming=false;this.span=null;this.spanAnchor=null;return idle('두 손을 조금 떨어뜨려 주세요');}
      if(!this.zooming||Math.abs(span-this.span)>.22){
        this.zooming=true;this.span=this.spanAnchor=span;
        return idle('양손 집기 · 벌리면 확대 / 모으면 축소');
      }
      this.span+=alpha*(span-this.span);
      const change=this.span-this.spanAnchor;
      if(Math.abs(change)<.008)return idle('양손 집기 · 벌리면 확대 / 모으면 축소');
      const dolly=clamp(.8*Math.log(this.span/this.spanAnchor),-dt*.8,dt*.8);
      this.spanAnchor=this.span;
      return {dx:0,dy:0,dolly,state:dolly>0?'양손 벌리기 · 확대':'양손 모으기 · 축소'};
    }
    // Do not rotate on the frame a two-hand zoom is released.
    if(this.zooming){this.zooming=false;this.span=null;this.spanAnchor=null;this.previous=null;this.smooth=null;return idle('확대·축소 정지');}
    if(!this.pinches[0]){this.previous=null;this.smooth=null;return idle('양손을 살짝 집고 벌리면 확대 · 한 손 핀치 이동은 회전');}
    const p=points[0];
    const s=this.smooth?{x:this.smooth.x+(p.x-this.smooth.x)*alpha,y:this.smooth.y+(p.y-this.smooth.y)*alpha}:p;
    const delta=this.previous?{dx:s.x-this.previous.x,dy:s.y-this.previous.y}:{dx:0,dy:0};
    this.previous=s;this.smooth=s;
    return {dx:Math.abs(delta.dx)<.001?0:clamp(delta.dx,-.02,.02),dy:Math.abs(delta.dy)<.001?0:clamp(delta.dy,-.02,.02),dolly:0,state:'한 손 핀치 · 회전'};
  }
}
