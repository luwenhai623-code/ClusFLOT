"""Exercise the actual HAR or CIFAR prefix code in a materialized runtime."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import torch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime.resolve()))
    from clusflot.core import prefix
    from clusflot.core.server import Upload
    from clusflot.models.prunable_models import build_submodel
    if args.runtime.name == "har":
        from clusflot.har import HARCNN
        ref = HARCNN()
    else:
        from clusflot.models.prunable_models import CIFAR10CNN
        ref = CIFAR10CNN(groupnorm=True)
    torch.set_num_threads(1)
    ref.requires_grad_(False)
    sub = build_submodel(ref, .75, channel_indices=prefix.indices(ref, .75))
    base = deepcopy(sub.state_dict())
    _, coords, cost = prefix.align(sub, ref)
    assert cost == 0 and coords.plans == ()
    with torch.no_grad():
        for p in sub.parameters():
            p.add_(4)
        projected = prefix.project(ref, sub, coords, downlink=True, alpha=.75)
        merged = prefix.aggregate(ref,[Upload(ref,3),Upload(sub,1)])
    for name, original in ref.state_dict().items():
        pos = prefix.leading(base[name])
        torch.testing.assert_close(projected.state_dict()[name], base[name]+1)
        expected = original.clone()
        expected[pos] += 1
        torch.testing.assert_close(merged.state_dict()[name],expected)
    print(f"{args.runtime.name}: fixed coordinates, proxy mixing and sample weighting passed")


if __name__ == "__main__":
    main()
