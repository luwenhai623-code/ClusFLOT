"""One-shot replay using the byte-checked CIFAR holdout reader from resume23."""
import run23
import resume23


def main():
    original=run23.load23
    original_init=run23.init
    def load(ds,archive,r):
        return resume23.load_cifar(archive,r) if ds=='cifar' else original(ds,archive,r)
    def init(ds,r,*args):
        s,o,c=original_init(ds,r,*args)
        if ds=='cifar' and r>=3:
            c['loader_correction_sha256']=run23.digest(run23.BASE/'resume23.py')
        return s,o,c
    run23.load23=load
    run23.init=init
    try:run23.main()
    finally:run23.load23,run23.init=original,original_init


if __name__=='__main__':main()
