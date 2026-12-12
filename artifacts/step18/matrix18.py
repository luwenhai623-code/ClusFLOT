"""Eight unique cells per dataset; the same Full is referenced by A, B, C."""
from pathlib import Path
from hashlib import sha256

ROOT=Path(__file__).resolve().parent
LOCK_SHA='3aa61130e4f57b753c3dc8c859de1b514a0f6f63d0cafa3ddb83a8763e119cea'
HAR_SHA='634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'
ARMS=('prefix','dense','full','no-sar','constant','none','mig','reset')
DATA=('har','cifar')
JOBS=[f'{d}-{a}' for d in DATA for a in ARMS]
REUSE={'har-full','har-prefix','har-dense','cifar-prefix','cifar-full','cifar-no-sar'}
NEW=[x for x in JOBS if x not in REUSE]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def policy(dataset,arm):
    if dataset not in DATA or arm not in ARMS:raise ValueError((dataset,arm))
    return dict(mapping=arm if arm in ('prefix','dense') else 'injective',
                alpha=.5 if dataset=='har' else .7,
                sar_lambda=0. if arm=='no-sar' else (1. if dataset=='har' else .01),
                migration=arm not in ('none','reset'),reset=arm not in ('none','mig'),
                gated=arm not in ('constant','none','mig'),detector=True)
