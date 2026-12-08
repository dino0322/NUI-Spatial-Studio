const fs=require('node:fs');
const path=require('node:path');
const {execFileSync}=require('node:child_process');
function resolveRuntime(saved={}) {
 const project=process.env.NUI_PROJECT_ROOT||saved.projectRoot||path.resolve(__dirname,'..');
 const envRoot=process.env.VIRTUAL_ENV||process.env.CONDA_PREFIX;
 const local=path.join(project,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python');
 const python=process.env.NUI_PYTHON||(envRoot?path.join(envRoot,process.platform==='win32'?'python.exe':'bin/python'):null)||saved.python||(fs.existsSync(local)?local:'python3');
 return {projectRoot:project,python:execFileSync(python,['-c','import sys; print(sys.executable)'],{encoding:'utf8'}).trim()};
}
module.exports={resolveRuntime};
