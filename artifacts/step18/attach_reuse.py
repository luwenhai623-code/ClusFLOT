"""Attach just the six source-verified logs to an independently trained matrix."""
import shutil
import sys
from pathlib import Path
from matrix18 import ROOT, digest
from verify18 import read, check

if __name__=='__main__':
    target=Path(sys.argv[1])
    check((target/'worker18.json').is_file(),'missing training receipt')
    check(target.resolve()!=(ROOT/'results').resolve(),'choose a new results path')
    for key,info in read(ROOT/'reuse.json').items():
        for name,expected in info['files'].items():
            src=ROOT/'results'/key/name
            dest=target/key/name
            check(digest(src)==expected,'modified frozen cell')
            if dest.exists():check(digest(dest)==expected,'conflicting existing cell')
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,dest)
