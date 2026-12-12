"""Copy only frozen Step 16 receipts and cells into a fresh results directory."""
import sys
import shutil
from pathlib import Path
from verify17 import ROOT, read, digest, check


def main():
    source=ROOT/'results'
    dest=Path(sys.argv[1])
    check((dest/'step17_worker.json').is_file(), 'no Step 17 training receipt')
    check(dest.resolve()!=source.resolve(),'specify a new results directory')
    frozen=read(source/'reused_files.json')
    for f,h in frozen.items():
        check(digest(source/f)==h,'invalid archived cell')
    for name in [*frozen,'worker_audit.json','reused_files.json']:
        out=dest/name
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():
            check(digest(out)==digest(source/name),'different file already exists')
        else:
            shutil.copyfile(source/name,out)


if __name__=='__main__':main()
