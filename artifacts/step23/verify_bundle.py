"""Check all checksums and reproduce artifact bytes without network, torch or raw data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
from report23 import HERE,build,check,digest,encode


def payload(root):
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p!=root/'SHA256SUMS' and '__pycache__' not in p.parts
            and p.name!='.DS_Store' and p.suffix!='.pyc'}


def verify(root):
    expected={s[66:]:s[:64] for s in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines()}
    observed=payload(root)
    check(expected==observed,'checksum mismatch '+str(sorted(k for k in set(observed)|set(expected)
                                                    if expected.get(k)!=observed.get(k))[:8]))
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        stats=build(root,dest)
        files=payload(dest)
        subset={k:v for k,v in observed.items() if k.startswith('tables/') or k in ('integrity.json','report.md')}
        check(files==subset,'recomputed differences '+str(sorted(k for k in set(files)|set(subset)
                                                      if files.get(k)!=subset.get(k))[:8]))
    return dict(passed=True,checked_files=len(expected),recomputed=files,
                trajectories=stats['new_trajectories']+stats['archived_trajectories'])


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--receipt',type=Path)
    a=args.parse_args()
    data=verify(HERE)
    if a.receipt:a.receipt.write_bytes(encode(data))
    print('VERIFIED',data['checked_files'],'files,',len(data['recomputed']),'recomputed outputs,',data['trajectories'],'trajectories')
