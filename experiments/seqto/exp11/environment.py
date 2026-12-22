"""Install only the private CPU wheels using a fresh environment, without network access."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from zipfile import ZipFile

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sys.version_info[:2]!=(3,12) or platform.system()!='Linux' or platform.machine()!='x86_64':
        p.error('Use Linux x86-64 and CPython 3.12')
    os.umask(0o077)
    dest=a.out.resolve()
    dest.mkdir(parents=True)
    manifest=Path(__file__).resolve().parents[1]/'completions/kit_files.json'
    wheels={k:v for k,v in json.loads(manifest.read_text()).items() if k.startswith('wheels/')}
    if len(wheels)!=11:
        raise ValueError('Unexpected kit manifest')
    (dest/'wheels').mkdir()
    with ZipFile(a.kit) as z:
        for name,h in wheels.items():
            if Path(name).name!=name.split('/',1)[1] or not name.endswith('.whl'):
                raise ValueError('Wheel path')
            data=z.read(name)
            if sha256(data).hexdigest()!=h:
                raise ValueError('Wheel hash mismatch '+name)
            (dest/name).write_bytes(data)
    env=dict(PATH=os.defpath,HOME=str(dest),PIP_CONFIG_FILE=os.devnull,LANG='C.UTF-8')
    subprocess.run([sys.executable,'-I','-m','venv',dest/'venv'],env=env,check=True)
    py=dest/'venv/bin/python'
    subprocess.run([py,'-I','-m','pip','--disable-pip-version-check','install','--no-index',
                    '--no-deps','--no-cache-dir',*sorted((dest/'wheels').glob('*.whl'))],env=env,check=True)
    subprocess.run([py,'-I','-m','pip','check'],env=env,check=True)
    print('Ready',py)
