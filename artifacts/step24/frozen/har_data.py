"""UCI-HAR. Reproducible train-only validation split and independent cohort locks.

Run once with --freeze, or use --audit to verify every byte against the frozen files.
The calibration path filters release records by the clean training allow-list before
parsing numeric values. The final path reuses the original, unmodified clean split.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'runtime'))
from clean import ARCHIVE, byte_matches, encode, require, verified
from clusflot.har import _open_release, CHANNELS
from clusflot.har_split import HARClientData, _pool_hash

LOCKS = ROOT / 'locks' / 'har'
MANIFEST = ROOT / 'har_split_clean.json'
CLEAN = '634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'
IDS = list(range(1, 31))
SEEDS = (42, 43, 44)
NAMESPACE = 0x484152  # ASCII HAR, separate from Step 19.
PREVIOUS = [2, 7, 9, 11, 18, 22, 27, 28, 29]


def digest(raw):
    return sha256(raw).hexdigest()


def immutable(name, obj, freeze=False):
    path = LOCKS / name
    b = encode(obj)
    if freeze and not path.exists():
        LOCKS.mkdir(exist_ok=True, parents=True)
        with path.open('xb') as output:
            output.write(b)
    require(path.read_bytes() == b, 'HAR lock changed: ' + name)
    return digest(b)


def clean_manifest():
    b = MANIFEST.read_bytes()
    require(digest(b) == CLEAN, 'Step 16 split changed')
    m = json.loads(b)
    require(m['archive_sha256'] == ARCHIVE and m['channels'] == list(CHANNELS),
            'release changed')
    return m


def assignments(r, validation_hash):
    """One draw per repeat. No resampling on imbalance or shifted narrow counts."""
    seed = SEEDS[r]
    children = np.random.SeedSequence([NAMESPACE, seed]).spawn(3)
    streams = {key: int(s.generate_state(1, dtype=np.uint32)[0])
               for key, s in zip(('width', 'domain', 'drift'), children)}
    widths, domains, draws = [np.random.Generator(np.random.PCG64(s)) for s in streams.values()]
    rho = {str(i): (j % 4) / 4 for j, i in enumerate(widths.permutation(IDS).tolist())}
    labels, shifts = {}, []
    for d, group in enumerate(domains.permutation(IDS).reshape(3, 10)):
        labels.update({str(i): d for i in group.tolist()})
        shifts.extend(draws.choice(group, 3, replace=False).tolist())
    after = {i: (d + int(int(i) in shifts)) % 3 for i, d in labels.items()}
    require(Counter(rho.values()) == {0.: 8, .25: 8, .5: 7, .75: 7}, 'widths')
    require(Counter(labels.values()) == {0: 10, 1: 10, 2: 10}, 'domains')
    require(len(set(shifts)) == 9 and Counter(labels[str(i)] for i in shifts) == {0: 3, 1: 3, 2: 3}, 'drift')
    return dict(rep=r, seed=seed, streams=streams, archive_sha256=ARCHIVE,
                manifest_sha256=CLEAN, validation_manifest_sha256=validation_hash,
                pruning_rates=rho, initial_label_offsets=labels, post_shift_label_offsets=after,
                shifted_subjects=sorted(shifts))


def training_pool(archive, manifest):
    """Read allow-listed records only, preserving original merged row indices.

    Both official release members contain participants' clean training records.
    Sequential decompression traverses other lines, but only allow-listed lines
    reach the numeric parser. Neither held-out labels nor signals are materialized.
    """
    require(digest(archive.read_bytes()) == ARCHIVE, 'HAR archive hash')
    keep = sorted(j for c in manifest['clients'].values() for j in c['train_indices'])
    require(len(set(keep)) == len(keep) == 7954, 'training coverage')
    train = set(keep)
    for c in manifest['clients'].values():
        require(train.isdisjoint(c['gap_indices']) and train.isdisjoint(c['test_indices']),
                'outer holdout leakage')
    parts = []
    with _open_release(archive) as opener:
        for part, start, length in [('train', 0, 7352), ('test', 7352, 2947)]:
            allow = {j - start for j in keep if start <= j < start + length}
            def parse(filename, dtype, ndmin):
                with opener(part + '/' + filename) as f:
                    selected = (line for j, line in enumerate(f) if j in allow)
                    a = np.loadtxt(selected, dtype=dtype, ndmin=ndmin)
                require(len(a) == len(allow), 'record count ' + filename)
                return a
            x = np.stack([parse(f'Inertial Signals/{ch}_{part}.txt', np.float32, 2)
                          for ch in CHANNELS], axis=1)
            y = parse(f'y_{part}.txt', np.int64, 1) - 1
            s = parse(f'subject_{part}.txt', np.int64, 1)
            parts.append((x, y, s))
    x, y, s = (np.concatenate(a) for a in zip(*parts))
    require(x.shape == (7954, 9, 128) and np.isfinite(x).all(), 'signals')
    require(set(y.tolist()) == set(range(6)) and set(s.tolist()) == set(IDS), 'roster')
    return np.asarray(keep), np.ascontiguousarray(x, dtype='<f4'), y, s


def split(archive):
    manifest = clean_manifest()
    keep, x, y, s = training_pool(Path(archive), manifest)
    clients, records, audits = {}, {}, {}
    markers = np.full(len(keep), -1, dtype=np.int8)
    # 1st independent check uses exact byte sets over *all* subjects, including
    # cross-subject pairs. The 2nd uses the original byte counter per subject.
    for sid in IDS:
        mask = s == sid
        src = manifest['clients'][str(sid)]['train_indices']
        require(keep[mask].tolist() == src, 'source order or subject changed')
        counts = []
        for label in range(6):
            rows = np.flatnonzero(mask & (y == label))
            n = len(rows)
            # nearest integer to 18% of the full training block (ties to even).
            nval = round(18 * n / 100)
            cutoff = n - nval - 2
            require(nval >= 1 and cutoff >= 1, 'activity coverage')
            markers[rows[:cutoff]] = 0
            markers[rows[cutoff:-nval]] = 1
            markers[rows[-nval:]] = 2
            counts.append([cutoff, 2, nval])
        indices = [np.flatnonzero(mask & (markers == k)) for k in range(3)]
        tr, gap, va = indices
        records[str(sid)] = {k + '_indices': keep[v].tolist()
                            for k, v in zip(('train', 'gap', 'validation'), indices)}
        require(sorted(keep[np.concatenate(indices)].tolist()) == src, 'lost source row')
        for label in range(6):
            activity = markers[mask & (y == label)]
            require((np.diff(activity) >= 0).all() and set(activity) == {0, 1, 2} and
                    np.count_nonzero(activity == 1) == 2, 'ordered activity')
        checks = byte_matches(x[tr], x[va])
        require(all(v == 0 for k, v in checks.items() if k != 'pairs'), 'train/validation overlap')
        audits[str(sid)] = dict(train=len(tr), discarded=len(gap), validation=len(va),
                by_activity_train_gap_validation=counts, pairs=checks['pairs'],
                validation_front_train_back=checks['test_front_train_back'],
                validation_back_train_front=checks['test_back_train_front'],
                full_matches=checks['full_matches'], affected_validation=checks['affected_tests'])
        clients[sid] = HARClientData(*[(torch.from_numpy(x[a]), torch.from_numpy(y[a]))
                                      for a in (tr, va)])
    require((markers >= 0).all(), 'unassigned')
    for lo, hi in zip(manifest['chain_offsets'], manifest['chain_offsets'][1:]):
        a, b = np.searchsorted(keep, [lo, hi])
        require((np.diff(markers[a:b]) >= 0).all(), 'noncontiguous recording chain')
    totals = {k: sum(v[k] for v in audits.values()) for k in audits['1']
              if k != 'by_activity_train_gap_validation'}
    require(totals['discarded'] == 360 and
            totals['train'] + totals['discarded'] + totals['validation'] == 7954, 'inner budget')
    cross = {}
    for k, a, b in [('validation_front_train_back', slice(64, None), slice(None, 64)),
                    ('validation_back_train_front', slice(None, 64), slice(64, None)),
                    ('full_matches', slice(None), slice(None))]:
        keys = {x[j, :, a].tobytes() for j in np.flatnonzero(markers == 0)}
        cross[k] = sum(x[j, :, b].tobytes() in keys for j in np.flatnonzero(markers == 2))
        require(cross[k] == 0, 'global overlap ' + k)
    source_hash = _pool_hash(*(torch.from_numpy(a) for a in (x, y, s)))
    validation = dict(protocol='har-clean-inner-validation-18pct-gap2-v1',
        parent_manifest_sha256=CLEAN, archive_sha256=ARCHIVE, train_pool_sha256=source_hash,
        clients=records, gap=2, validation_count_rule='round(18*n/100), then drop two preceding windows',
        pool_order='zero-based original indices in official train then official test order')
    proof = dict(passed=True, clean_train_rows=len(keep), parsed_outer_test_rows=0,
        parsed_outer_gap_rows=0, subjects_all_six_both=30, clients=audits, totals=totals,
        global_exact_match_check=cross, comparison='little-endian float32, C-order, nine signal channels',
        train_pool_sha256=source_hash, parent_manifest_sha256=CLEAN,
        ranges={k:[min(t[k] for t in audits.values()),max(t[k] for t in audits.values())]
                for k in ('train','validation')})
    return clients, validation, proof


def audit(archive, freeze=False):
    clients, val, proof = split(archive)
    vhash = immutable('validation.json', val, freeze)
    locks = [assignments(r, vhash) for r in range(3)]
    require(len({v for p in locks for v in p['streams'].values()}) == 9, 'seed collision')
    for k in ('pruning_rates', 'initial_label_offsets', 'shifted_subjects'):
        require(len({encode(p[k]) for p in locks}) == 3, 'missing redraw ' + k)
    for p in locks:
        require(p['shifted_subjects'] != PREVIOUS, 'reused legacy roster')
    proof.update(validation_manifest_sha256=vhash,
        design='one PCG64 draw per stream from SeedSequence([0x484152, seed]).spawn(3), width/domain/drift',
        replicates=[dict(rep=r, seed=p['seed'], streams=p['streams'],
            assignment_sha256=immutable(f'rep{r}.json', p, freeze),
            shifted_subjects=p['shifted_subjects'],
            shifted_narrow=sum(p['pruning_rates'][str(i)] == .75 for i in p['shifted_subjects']))
            for r,p in enumerate(locks)])
    immutable('audit.json', proof, freeze)
    return clients, locks, proof


def load(archive, rep, validation=False):
    """Return the Step 18 runner's participant, assignment and before/after arrays."""
    from run_har_smoke import DriftScenario
    require(rep in (0, 1, 2), 'rep must be 0/1/2')
    archive = Path(archive)
    if validation:
        people, plans, _ = audit(archive)
        lock = plans[rep]
    else:
        clean_manifest()
        people, check = verified(archive)
        require(check['manifest_sha256'] == CLEAN and check['passed'], 'outer split audit')
        vh = digest((LOCKS / 'validation.json').read_bytes())
        lock = assignments(rep, vh)
        immutable(f'rep{rep}.json', lock)
    rates = {int(i): v for i,v in lock['pruning_rates'].items()}
    domain = DriftScenario({int(i): v for i,v in lock['initial_label_offsets'].items()},
                           set(lock['shifted_subjects']))
    data = {after: {i:(p.arrays('train', offsets[i]), p.arrays('test', offsets[i]),
                       offsets[i], after and i in domain.shifted_subjects)
                    for i,p in people.items()}
            for after, offsets in [(False, domain.initial_offsets), (True, domain.post_shift_offsets)]}
    return people, rates, domain, data, lock


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--audit', action='store_true')
    mode.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, _, report = audit(args.archive, freeze=args.freeze)
    print(json.dumps({k: v for k,v in report.items() if k != 'clients'}, indent=2))
