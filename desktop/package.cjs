const path=require('node:path');
const fs=require('node:fs');
const {packager}=require('@electron/packager');
async function main(){
 const root=path.resolve(__dirname,'..');
 fs.writeFileSync(path.join(__dirname,'runtime.json'),JSON.stringify({projectRoot:root,python:process.env.NUI_PYTHON||'/opt/homebrew/anaconda3/envs/cvmax26/bin/python'},null,2));
 const paths=await packager({dir:__dirname,out:path.join(__dirname,'release'),name:'NUI Spatial Studio',executableName:'NUI Spatial Studio',platform:'darwin',arch:'arm64',appBundleId:'studio.nui.spatial',appCategoryType:'public.app-category.graphics-design',appVersion:'0.2.0',icon:path.join(__dirname,'icon.icns'),overwrite:true,asar:false,prune:true,ignore:[/^\/release($|\/)/,/^\/.*\.test\.cjs$/,/^\/icon\.iconset($|\/)/],extendInfo:{NSCameraUsageDescription:'사진을 손동작으로 모으고 펼치기 위해 카메라를 사용합니다. 영상은 기기 안에서만 처리됩니다.',NSHighResolutionCapable:true},osxSign:false});
 console.log(paths.join('\n'));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
