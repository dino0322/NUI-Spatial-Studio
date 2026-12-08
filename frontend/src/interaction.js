export const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
// Mirrors the video element's object-fit:cover geometry, not just landmark x.
export function cameraPoint(point,vw,vh,width,height){
 const scale=Math.max(width/vw,height/vh);
 return {x:width-(point.x*vw*scale-(vw*scale-width)/2),y:point.y*vh*scale-(vh*scale-height)/2};
}
export class PinchTransfer {
 constructor(){this.reset();}
 reset(){this.state='photo';this.origin='photo';this.pinched=false;this.since=null;this.releaseSince=null;this.identity=null;this.last=null;this.armed=false;}
 cancel(){this.state=this.origin;this.pinched=false;this.since=null;this.releaseSince=null;this.armed=false;}
 update({ratio,point,identity,now,hit=false,destinationHit=false,ready=false}){
  if(!ready||ratio===null||this.last!==null&&now-this.last>600||this.identity!==null&&identity!==this.identity){this.cancel();this.identity=identity;this.last=now;return null;}
  this.identity=identity;this.last=now;
  const closed=ratio<(this.pinched?.55:.4);
  if(closed&&!this.pinched){this.since=now;this.armed=hit;this.origin=this.state==='field'?'field':'photo';}
  this.pinched=closed;
  if(closed&&this.state==='held'&&destinationHit){this.state=this.origin='field';this.armed=false;return {type:'place',point};}
  if(closed){this.releaseSince=null;if(this.armed&&now-this.since>=120){this.state='held';return {type:'gather',point};}}
  else{
   this.since=null;
   if(this.state==='held'){
    if(this.releaseSince===null)this.releaseSince=now;
    if(now-this.releaseSince>=120){this.state='field';this.origin='field';this.armed=false;this.releaseSince=null;return {type:'release',point};}
   }else this.armed=false;
  }
  return null;
 }
}
