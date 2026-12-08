import test from 'node:test';
import assert from 'node:assert/strict';
import {GestureController} from './gestures.js';
function hand(x,ratio=.3){const p=Array.from({length:21},()=>({x,y:0.5}));p[5]={x:x-.1,y:.5};p[17]={x:x+.1,y:.5};p[4]={x,y:.4};p[8]={x:x+ratio*.2,y:.4};return p;}
test('tracking loss clears drag history and never jumps on reacquisition',()=>{const g=new GestureController();g.update([hand(.3)]);assert.notEqual(g.update([hand(.4)]).dx,0);assert.equal(g.update([]).dx,0);assert.equal(g.update([hand(.8)]).dx,0);});
test('pinch hysteresis releases above exit threshold',()=>{const g=new GestureController();g.update([hand(.3,.4)]);assert.equal(g.pinches[0],true);g.update([hand(.3,.5)]);assert.equal(g.pinches[0],true);g.update([hand(.3,.6)]);assert.equal(g.pinches[0],false);});
const pair=(gap,ratio=.65)=>[hand(.5-gap/2,ratio),hand(.5+gap/2,ratio)];
test('relaxed two-hand pinch zooms without entry jump or rotation',()=>{
 const g=new GestureController();assert.equal(g.update(pair(.3)).dolly,0);
 const spread=g.update(pair(.42));assert(spread.dolly>0);assert.equal(spread.dx,0);assert.equal(spread.dy,0);
 assert(g.update(pair(.26)).dolly<0);
});
test('comfortable pinch has separate start and release thresholds',()=>{
 const g=new GestureController();g.update(pair(.3,.65));assert(g.update(pair(.4,.85)).dolly>0);
 assert.equal(g.update(pair(.45,1.05)).dolly,0);
 assert.equal(g.update(pair(.5,.85)).dolly,0);
 assert.equal(g.update(pair(.5,.65)).dolly,0);
});
test('hand result order and common translation do not change zoom',()=>{
 const g=new GestureController();g.update([hand(.3,.65),hand(.7,.65)]);
 assert.equal(g.update([hand(.7,.65),hand(.3,.65)]).dolly,0);
 assert.equal(g.update([hand(.4,.65),hand(.8,.65)]).dolly,0);
});
test('loss, release and stale frames re-anchor without jumps',()=>{
 const g=new GestureController();g.update(pair(.3),{now:0});assert(g.update(pair(.4),{now:65}).dolly>0);
 assert.equal(g.update([hand(.8)],{now:130}).dx,0);
 assert.equal(g.update(pair(.6),{now:195}).dolly,0);
 assert.equal(g.update(pair(.7),{now:800}).dolly,0);
 g.update([]);assert.equal(g.update(pair(.4)).dolly,0);
});
test('jitter is ignored but slow intentional spreading accumulates',()=>{
 const g=new GestureController();g.update(pair(.4));
 for(let i=0;i<20;i++)assert.equal(g.update(pair(.4+(i%2?.002:-.002))).dolly,0);
 let total=0;for(let i=1;i<=30;i++)total+=g.update(pair(.4+i*.001)).dolly;
 assert(total>0);
});
test('open palms, missing joints and overlapping hands cannot zoom',()=>{
 const g=new GestureController();g.update(pair(.4,1.2));assert.equal(g.update(pair(.6,1.2)).dolly,0);
 assert.equal(g.update(pair(.05)).dolly,0);assert.equal(g.update([[]]).dolly,0);
 assert.equal(g.update(pair(.4)).dolly,0);
});
