import * as THREE from 'three';
export class PhotoParticles {
 constructor(root){
  this.root=root;this.renderer=new THREE.WebGLRenderer({alpha:true,antialias:false});this.renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));this.renderer.setClearColor(0,0);root.append(this.renderer.domElement);
  this.scene=new THREE.Scene();this.camera=new THREE.OrthographicCamera(0,1,0,1,-3000,3000);this.camera.position.z=1000;
  this.state='photo';this.t=1;this.source=null;this.target=null;this.pointer={x:0,y:0};this.yaw=-.12;this.pitch=.06;this.zoom=1;
  this.resize();
 }
 resize(){this.width=this.root.clientWidth;this.height=this.root.clientHeight;this.renderer.setSize(this.width,this.height);Object.assign(this.camera,{right:this.width,bottom:this.height});this.camera.updateProjectionMatrix();}
 load(data,image){
  this.clear();this.data=data;
  const canvas=document.createElement('canvas');canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(image,0,0);const rgba=ctx.getImageData(0,0,canvas.width,canvas.height).data;
  const axes=[0,1,2].map(axis=>Array.from({length:data.count},(_,i)=>data.positions[i*3+axis]).sort((a,b)=>a-b));
  this.center=axes.map(a=>(a[Math.floor(a.length*.01)]+a[Math.floor(a.length*.99)])/2);this.extents=axes.map(a=>a[Math.floor(a.length*.99)]-a[Math.floor(a.length*.01)]);
  this.positions=new Float32Array(data.count*3);const colors=new Float32Array(data.count*3);
  for(let i=0;i<data.count;i++){const x=Math.min(canvas.width-1,Math.floor(data.uv[i*2]*canvas.width)),y=Math.min(canvas.height-1,Math.floor(data.uv[i*2+1]*canvas.height));const p=(y*canvas.width+x)*4;
   const c=new THREE.Color(rgba[p]/255,rgba[p+1]/255,rgba[p+2]/255).convertSRGBToLinear();colors.set([c.r,c.g,c.b],i*3);}
  this.geometry=new THREE.BufferGeometry();this.geometry.setAttribute('position',new THREE.BufferAttribute(this.positions,3).setUsage(THREE.DynamicDrawUsage));this.geometry.setAttribute('color',new THREE.BufferAttribute(colors,3));
  this.material=new THREE.PointsMaterial({size:3,vertexColors:true,sizeAttenuation:false,transparent:true,opacity:0,depthWrite:true});
  this.points=new THREE.Points(this.geometry,this.material);this.points.frustumCulled=false;this.scene.add(this.points);this.state='photo';this.t=1;this.snapshot=null;
 }
 clear(){if(this.points){this.scene.remove(this.points);this.geometry.dispose();this.material.dispose();}this.points=null;this.data=null;}
 layout(source,target){this.source=source;this.target=target;}
 transition(state,point){if(!this.points)return;if(point)this.pointer=point;if(state===this.state)return;this.snapshot=this.positions.slice();this.state=state;this.t=0;}
 reset(){this.transition('photo');this.yaw=-.12;this.pitch=.06;this.zoom=1;}
 update(dt,now){
  if(!this.points||!this.source||!this.target){this.renderer.render(this.scene,this.camera);return;}
  this.t=Math.min(1,this.t+dt/(matchMedia('(prefers-reduced-motion: reduce)').matches?.15:.65));const ease=this.t*this.t*(3-2*this.t),d=this.data,depth=d.camera.median_depth;
  const scale=Math.max(this.target.width/Math.max(this.extents[0],1e-6),this.target.height/Math.max(this.extents[1],1e-6))*1.04*this.zoom;
  const cy=Math.cos(this.yaw),sy=Math.sin(this.yaw),cp=Math.cos(this.pitch),sp=Math.sin(this.pitch);
  for(let i=0;i<d.count;i++){
   let x,y,z;
   if(this.state==='photo'){x=this.source.left+d.uv[i*2]*this.source.width;y=this.source.top+d.uv[i*2+1]*this.source.height;z=0;}
   else if(this.state==='held'){const a=i*2.399963+now*.0003,r=5+22*Math.sqrt((i*.618034)%1);x=this.pointer.x+Math.cos(a)*r;y=this.pointer.y+Math.sin(a)*r;z=Math.sin(i)*18;}
   else{const a=d.positions[i*3]-this.center[0],b=d.positions[i*3+1]-this.center[1],c=d.positions[i*3+2]-this.center[2];const rx=a*cy+c*sy,rz=-a*sy+c*cy;
    x=this.target.left+this.target.width/2+rx*scale;y=this.target.top+this.target.height/2+(b*cp-rz*sp)*scale;z=-(b*sp+rz*cp)*scale;}
   const k=i*3,from=this.snapshot;
   this.positions[k]=from?from[k]+(x-from[k])*ease:x;this.positions[k+1]=from?from[k+1]+(y-from[k+1])*ease:y;this.positions[k+2]=from?from[k+2]+(z-from[k+2])*ease:z;
  }
  this.geometry.attributes.position.needsUpdate=true;this.material.opacity=this.state==='photo'?1-ease:1;this.material.size=this.state==='held'?2.3:Math.max(2,Math.min(5,this.target.width/160));
  this.renderer.clear();

  this.renderer.render(this.scene,this.camera);this.renderer.setScissorTest(false);
 }
 dispose(){this.clear();this.renderer.dispose();this.renderer.domElement.remove();}
}
