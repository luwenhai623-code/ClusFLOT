"""Step 18b. Two extra matched HAR arms. REUSE marks original Step 18 log schemas."""
from pathlib import Path
from hashlib import sha256

ROOT=Path(__file__).resolve().parent
LOCK_SHA='3aa61130e4f57b753c3dc8c859de1b514a0f6f63d0cafa3ddb83a8763e119cea'
HAR_SHA='634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'
ARMS=('prefix','full','no-sar','prefix-zero','mild')
DATA=('har',)
JOBS=['har-'+a for a in ARMS]
REUSE={'har-full','har-prefix','har-dense','cifar-prefix','cifar-full','cifar-no-sar'}
NEW=['har-prefix-zero','har-mild']


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def policy(dataset,arm):
    if dataset!='har' or arm not in ARMS:raise ValueError((dataset,arm))
    return dict(mapping='prefix' if arm.startswith('prefix') else 'injective',
                alpha=.5, sar_lambda={'no-sar':0.,'prefix-zero':0.,'mild':.01}.get(arm,1.),
                migration=True,reset=True,gated=True,detector=True)
