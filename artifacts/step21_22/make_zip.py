"""Create a local, self-verifying archive after the complete audit."""
import hashlib,json,zipfile,subprocess,sys
from pathlib import Path
base=Path(__file__).resolve().parent
name='ClusFLOT-Step21-22'
assert json.loads((base/'integrity.json').read_bytes())['passed']
items=[p for p in sorted(base.rglob('*')) if p.is_file() and not p.is_symlink() and
       not any(a.startswith('.') or a=='__pycache__' for a in p.relative_to(base).parts) and
       p.name!='SHA256SUMS' and p.suffix not in ('.zip','.pyc','.tmp','.dl')]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=base/'SHA256SUMS'
manifest.write_text(''.join(sha(f)+'  '+f.relative_to(base).as_posix()+'\n' for f in items), encoding='utf8')
subprocess.run([sys.executable,str(base/'verify_bundle.py')],check=True)
target=base.parent.parent/(name+'.zip')
temp=target.with_suffix('.tmp')
with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in [*items,manifest]:z.write(p,name+'/'+p.relative_to(base).as_posix())
with zipfile.ZipFile(temp) as z:
    assert len(z.namelist())==len(items)+1 and z.testzip() is None
    for p in [*items,manifest]:assert z.read(name+'/'+p.relative_to(base).as_posix())==p.read_bytes()
temp.replace(target)
target.with_suffix('.zip.sha256').write_text(sha(target)+'  '+target.name+'\n')
print(target,len(items)+1,target.stat().st_size,sha(target))
