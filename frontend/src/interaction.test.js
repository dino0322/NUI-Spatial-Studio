import test from 'node:test';
import assert from 'node:assert/strict';
import {PinchTransfer,cameraPoint} from './interaction.js';
const input=(now,ratio=.2,hit=true)=>({now,ratio,hit,identity:'Left',point:{x:100,y:200},ready:true});
test('pinch must start over photo and be held before capture; open deploys once',()=>{
 const g=new PinchTransfer();assert.equal(g.update(input(0)),null);assert.equal(g.update(input(60)),null);
 assert.equal(g.update(input(130)).type,'gather');assert.equal(g.state,'held');
 assert.equal(g.update(input(180,.8)),null);assert.equal(g.update(input(310,.8)).type,'release');assert.equal(g.state,'field');assert.equal(g.update(input(400,.8)),null);
});
test('pinch outside target never captures by drifting across target',()=>{
 const g=new PinchTransfer();g.update(input(0,.2,false));assert.equal(g.update(input(150)),null);assert.equal(g.state,'photo');
});
test('tracking loss, stale frames and hand identity changes cancel instead of deploying',()=>{
 for(const change of [{ratio:null},{identity:'Right'},{now:900}]){const g=new PinchTransfer();g.update(input(0));g.update(input(140));assert.equal(g.state,'held');assert.equal(g.update({...input(180),...change}),null);assert.equal(g.state,'photo');}
});
test('disabled and brief pinches never capture; release hysteresis tolerates jitter',()=>{
 const g=new PinchTransfer();g.update({...input(0),ready:false});g.update(input(50));assert.equal(g.update(input(180,.48)).type,'gather');assert.equal(g.state,'held');g.update(input(240,.7));g.update(input(280,.2));assert.equal(g.state,'held');
});
test('mirrored cover coordinates match wide and narrow webcam layouts',()=>{
 assert.deepEqual(cameraPoint({x:.5,y:.5},1280,720,1000,1000),{x:500,y:500});
 const p=cameraPoint({x:0,y:0},1280,720,1280,720);assert.deepEqual(p,{x:1280,y:0});
});

test('moderate inference stalls still allow deliberate pinch release',()=>{
 const g=new PinchTransfer();g.update(input(0));g.update(input(140));
 assert.equal(g.state,'held');g.update(input(480,.8));
 assert.equal(g.update(input(620,.8)).type,'release');
});

test('held pinch entering destination places once without opening fingers',()=>{
 const g=new PinchTransfer();g.update(input(0));g.update(input(140));
 assert.equal(g.update({...input(180),destinationHit:true}).type,'place');
 assert.equal(g.state,'field');assert.equal(g.update({...input(220),destinationHit:true}),null);
});
test('destination does not deploy an uncaptured photo',()=>{
 const g=new PinchTransfer();assert.equal(g.update({...input(0,.2,false),destinationHit:true}),null);
 assert.equal(g.update({...input(180,.2,false),destinationHit:true}),null);assert.equal(g.state,'photo');
});
