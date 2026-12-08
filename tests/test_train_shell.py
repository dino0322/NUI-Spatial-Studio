"""Regression: changing XDG cache must not hide existing HF credentials."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def run_probe(tmp_path, overrides):
    probe = tmp_path/'python-probe'
    probe.write_text('#!'+sys.executable+'\nimport os,json\nprint(json.dumps({k:os.environ.get(k) for k in ["HF_HOME","HF_TOKEN_PATH","XDG_CACHE_HOME"]}))\n')
    probe.chmod(0o755)
    env = {k:v for k,v in os.environ.items() if k not in ('HF_HOME','HF_TOKEN_PATH','HF_TOKEN','XDG_CACHE_HOME')}
    env.update(NUI_PYTHON=str(probe), **overrides)
    result = subprocess.run(['bash',str(ROOT/'train.sh'),'auth-check'],env=env,cwd=tmp_path,text=True,capture_output=True,check=True)
    return json.loads(result.stdout)

def test_default_hf_login_survives_cache_redirect(tmp_path):
    state = run_probe(tmp_path,{})
    assert state['HF_HOME']==str(Path.home()/'.cache/huggingface')
    assert state['XDG_CACHE_HOME']==str(ROOT/'.cache')

def test_original_xdg_hf_location_preserved(tmp_path):
    state = run_probe(tmp_path,{'XDG_CACHE_HOME':str(tmp_path/'original-cache')})
    assert state['HF_HOME']==str(tmp_path/'original-cache/huggingface')

def test_explicit_hf_overrides_preserved(tmp_path):
    state = run_probe(tmp_path,{'HF_HOME':str(tmp_path/'custom-hf'),'HF_TOKEN_PATH':str(tmp_path/'custom-token')})
    assert state['HF_HOME']==str(tmp_path/'custom-hf')
    assert state['HF_TOKEN_PATH']==str(tmp_path/'custom-token')
