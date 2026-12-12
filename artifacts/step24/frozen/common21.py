"""Locked inputs, hardware receipts and atomically published archives."""
from pathlib import Path
import sys,hashlib,zipfile,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
from run19 import enc,digest,check,plan,put,frozen
import torch,ot
import run_har_bench as hb
from clusflot.models.prunable_models import CIFAR10CNN
from clusflot.har import HARCNN
from clusflot.core import prefix
def read(path):return json.loads(path.read_bytes())
def env():
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.device_count()==1,'CUDA')
    prev=read(ROOT/'locks/cifar/worker.json')
    env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
             pot=ot.__version__,threads=torch.get_num_threads())
    uuid=hashlib.sha256(str(torch.cuda.get_device_properties(0).uuid).encode()).hexdigest()
    check(env==prev['environment'] and uuid==prev['gpu_uuid_sha256'],'Step 19 machine mismatch')
    check(env['gpu']=='NVIDIA GeForce RTX 5060 Ti' and env['torch']=='2.9.1+cu128' and env['pot']=='0.9.7.post1','GPU')
    for f,h in prev['runtime'].items():check(digest(ROOT/'runtime'/f)==h,f)
    check(digest(ROOT/'run19.py')==prev['worker_sha256'],'frozen allocator')
    check(digest(ROOT/'har_split_clean.json')=='634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46','HAR')
    return dict(**env,gpu_uuid_sha256=uuid)
def cifar(path,r):
    check(digest(path)==frozen['rep0']['archive_sha256'],'CIFAR')
    p=ROOT/'locks/cifar'
    for f,h in read(p/'batch.json').items():check(digest(p/f)==h,f)
    lock,clients,meta,rates,domain=plan(r,path,p)
    data={}
    for after,offsets in [(False,domain.initial_offsets),(True,domain.post_shift_offsets)]:
        data[after]={i:(c.arrays('train',rotation_quarters=offsets[i]),c.arrays('test',rotation_quarters=offsets[i]),
                   offsets[i],after and i in domain.shifted_subjects) for i,c in clients.items()}
    return clients,rates,domain,data,read(p/f'rep{r}.json')
def package(folder):
    archive=folder.with_suffix('.zip')
    tmp=folder.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(folder.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(folder.parent).as_posix())
    tmp.replace(archive)
    print('DONE',folder.name,digest(archive),flush=True)
