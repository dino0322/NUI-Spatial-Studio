const test=require('node:test');const assert=require('node:assert/strict');const {sameOrigin,allowCamera}=require('./security.cjs');
const origin='http://127.0.0.1:43210';
test('camera only for own local origin and video request',()=>{
 assert(allowCamera('media',{requestingUrl:origin+'/',mediaTypes:['video']},origin));
 assert(!allowCamera('media',{requestingUrl:'https://example.com',mediaTypes:['video']},origin));
 assert(!allowCamera('media',{requestingUrl:origin,mediaTypes:['audio']},origin));
 assert(!allowCamera('geolocation',{requestingUrl:origin},origin));
 assert(!sameOrigin('http://127.0.0.1:8000',origin));
});
