function sameOrigin(url,origin){try{return new URL(url).origin===origin;}catch{return false;}}
function allowCamera(permission,details,origin){return permission==='media'&&sameOrigin(details.requestingUrl||details.securityOrigin||'',origin)&&(!details.mediaTypes||details.mediaTypes.length>0&&details.mediaTypes.every(t=>t==='video'));}
module.exports={sameOrigin,allowCamera};
