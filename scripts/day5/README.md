# Day 5 experiment reproduction

Check out `day5-seed42` and use Python 3.11 with the Day 4 CUDA requirements. From the repository root, prepare the frozen CIFAR and HAR source trees and apply the dataset-specific diffs. Use a fresh output directory.

```sh
python scripts/day5/build.py /tmp/clusflot-day5
python /tmp/clusflot-day5/matrix.py --har /path/to/uci-har.zip --cifar /path/to/cifar-10-python.tar.gz
```

The matrix runs serially on one CUDA GPU. To select cells add, for example, `--only har-prefix scale-50-clusflot`. Each completed cell writes a ZIP to the build directory's `results/`. Extract the cell ZIPs under `artifacts/day5/raw/` to reproduce the tables with `python scripts/day5/report.py` and the figures with `python scripts/day5/render.py` (Matplotlib). The official data archives are supplied separately. The build includes the fixed HAR split.

The public CIFAR runtime input is the source ZIP in the Day 4 final tag. The HAR input is the retained `source/day3-hotfix` tree for seed 42. Full baselines and both default sweep points load directly from those archived results. The paired scalability runs use the same full dataset at every N. Round 11 begins the new rotation domain in the 20-round runs.
