"""Step 19. Replay one 40-round cell. No training dependencies.

R1 initializes assignments. A move is a change of persistent cluster ID in R2–40.
The alarm denominator includes only clients actually eligible to test a threshold.
An MSCFL trigger requests one global reclustering, which can move any participant.
Its mask distances are log inputs. Raw masks are not part of clients.jsonl.

The four R21 outcomes partition the nine shifted clients. First count all clients
already in their target at dispatch, including any later ejections. Of those who
needed a move, classify an arrival as correct, a move elsewhere or an alarm with
no move as wrong, and no alarm and no move as missed. Separate counts distinguish
actual misroutes, alerts with no move and ejections. Unflagged MSCFL movers are
classified by destination. Detection counts always use individual alerts.

Cluster IDs are mapped to rotation domains once from R20. The default counts use a
deterministic assignment even when the domain labels are ambiguous. The strict_*
counts exclude ambiguous targets. For methods without a detector, counts and
participant outcomes are None. Alarm rates should not use all rounds as exposure.
"""
from collections import Counter
from itertools import permutations
import json
from math import isclose, isfinite
from statistics import mean, pstdev


_METHODS = {"heterofl", "fedrolex", "mscfl", "subflot", "prefix", "clusflot"}
_DETECTORS = {"mscfl", "prefix", "clusflot"}
_IDS = tuple(str(i) for i in range(1, 31))
_OUTCOMES = ("already", "correct", "wrong", "missed")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _same(a, b):
    if a is None or b is None:
        return a is b
    return isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def frozen_mapping(people):
    """Same convention as day4_final_cifar_report.frozen_mapping, with no look-ahead."""
    table = [[sum(p["cluster"] == c and p["label_offset"] == d for p in people.values())
              for d in range(3)] for c in range(3)]
    scores = [(sum(table[c][m[c]] for c in range(3)), m) for m in permutations(range(3))]
    best = max(n for n, _ in scores)
    optima = [m for n, m in scores if n == best]
    target = {str(d): optima[0].index(d) for d in range(3)}
    candidates = {str(d): sorted({m.index(d) for m in optima}) for d in range(3)}
    ambiguous = {}
    for d, c in target.items():
        row = table[c]
        modes = [j for j, n in enumerate(row) if n == max(row)]
        ambiguous[d] = len(candidates[d]) > 1 or modes != [int(d)] or max(row) == 0
    return dict(mapping_source_round=20, cluster_by_rotation_counts=table,
                hungarian_matched_clients=best, number_of_optimal_assignments=len(optima),
                rotation_to_target_cluster=target, target_candidates=candidates,
                target_ambiguous=ambiguous, mapping_frozen_before_drift=True,
                algorithm="Exhaustive 3! maximum assignment, lexicographic tie choice. "
                          "Strict counts exclude non-unique and nonmodal targets.")


def _directional(p, t, history, previous_alarm, where):
    age = 3 if previous_alarm is None else t - previous_alarm - 1
    _check(p["migration_age"] == age, where + " age")
    _check(_same(p["dispatch_alpha"], 0.9 if age == 0 else 0.7), where + " alpha")
    threshold = None
    if len(history) == 5:
        mu = mean(history)
        threshold = mu + 2 * max(pstdev(history), 0.08 * mu, 1e-6)
    _check(_same(p["threshold"], threshold), where + " threshold")
    score = 0.5 * (p["transport_cost"] + 1.0 - p["direction_cosine"])
    _check(isfinite(score) and _same(p["cost"], score), where + " score")
    eligible = threshold is not None and age >= 3
    # Compare to the recorded float after independent replay, mirroring NumPy rounding.
    alarm = eligible and score > p["threshold"]
    choices = p["candidate_similarities"]
    if alarm:
        _check(set(choices) == {"0", "1", "2"} and all(map(isfinite, choices.values())),
               where + " candidate scores")
        source = str(p["source_cluster"])
        order = [source] + sorted(set(choices) - {source})
        _check(str(p["cluster"]) == max(order, key=choices.get), where + " direction choice")
        history.clear()
    else:
        _check(not choices and (t == 1 or p["source_cluster"] == p["cluster"]),
               where + " unflagged migration")
        history.append(score)
        del history[:-5]
    return eligible, alarm


def _mscfl(p, previous, t, where):
    distance = p["hamming_distance"]
    if t == 1:
        _check(distance is None, where + " initial mask")
    else:
        _check(type(distance) is int and 0 <= distance <= p["mask_bits"] and distance % 2 == 0,
               where + " Hamming distance")
    _check(p["cost"] == (0 if distance is None else distance), where + " Hamming cost")
    threshold = 1.1 * previous["hamming_distance"] if t >= 3 else None
    _check(_same(p["threshold"], threshold), where + " Hamming threshold")
    return threshold is not None, threshold is not None and distance > threshold


def _outcome(i, p, eligible, mapping):
    applies = mapping is not None
    src, dst = p["source_cluster"], p["cluster"]
    d = str(p["label_offset"])
    target = mapping["rotation_to_target_cluster"][d] if applies else None
    ambiguous = mapping["target_ambiguous"][d] if applies else None
    alarm, move = p["triggered"], p["migrated"]
    category = None
    if applies:
        if src == target:
            category = "already"
        elif dst == target:
            category = "correct"
        elif move or alarm:
            category = "wrong"
        else:
            category = "missed"
    return dict(client=int(i), rho=p["rho"], rotation_r21=90 * int(d),
                source_cluster=src if applies else None, cluster_r21=dst if applies else None,
                target_cluster=target, target_ambiguous=ambiguous,
                eligible=eligible if applies else None, triggered=alarm if applies else None,
                migrated=move if applies else None, outcome=category,
                strict_outcome=None if ambiguous else category,
                departed=(category == "already" and move) if applies else None,
                stayed_wrong=(category == "wrong" and not move) if applies else None,
                moved_wrong=(category == "wrong" and move) if applies else None)


def _classify(group):
    counts = Counter(p["outcome"] for p in group)
    result = {name + "_r21": counts[name] for name in _OUTCOMES}
    for name in ("departed", "stayed_wrong", "moved_wrong"):
        result[name + "_r21"] = sum(p[name] for p in group)
    result["needed_hits_r21"] = sum(p["triggered"] for p in group if p["outcome"] != "already")
    _check(sum(counts[k] for k in _OUTCOMES) == len(group) and
           result["stayed_wrong_r21"] + result["moved_wrong_r21"] == counts["wrong"],
           "R21 classification inconsistent")
    return result


def audit(method, logs, rows):
    """Return flat per-cell event counts, nine R21 records and the frozen R20 mapping."""
    _check(method in _METHODS, "Unknown method " + str(method))
    _check(len(logs) == len(rows) == 40, "Need 40 rounds")
    active = method in _DETECTORS
    domains = {i: logs[0]["clients"][i]["label_offset"] for i in _IDS}
    drift = {i for i in _IDS if logs[0]["clients"][i]["in_shift_group"]}
    _check(Counter(domains.values()) == {0: 10, 1: 10, 2: 10} and
           Counter(domains[i] for i in drift) == {0: 3, 1: 3, 2: 3}, "Domain or drift balance")
    history = {i: [] for i in _IDS}
    last_alarm = dict.fromkeys(_IDS)
    previous = {}
    metrics = dict(before_alarms=0, before_eligible=0, control_alarms=0, control_eligible=0,
                   reclusters=0, moves=0, moves_unflagged=0, hits_r21=0, eligible_r21=0,
                   moves_r21=0, ambiguous_r21=0)
    mapping = None
    people = []
    for t, (log, row) in enumerate(zip(logs, rows, strict=True), 1):
        clients = log["clients"]
        label = f"{method} R{t}"
        _check(log["round"] == int(row["round"]) == t and set(clients) == set(_IDS),
               label + " participants")
        flags, moves = set(), set()
        for i in _IDS:
            p = clients[i]
            where = f"{label} client {i}"
            shifted = i in drift and t > 20
            _check(p["shifted"] is shifted and p["in_shift_group"] is (i in drift) and
                   p["label_offset"] == (domains[i] + int(shifted)) % 3, where + " rotation")
            src = 0 if t == 1 else previous[i]["cluster"]
            dst = p["cluster"]
            moved = t > 1 and src != dst
            _check(p["source_cluster"] == src and dst in range(3 if active else 1)
                   and p["migrated"] is moved, where + " cluster history")
            if method == "mscfl":
                eligible, alarm = _mscfl(p, previous.get(i), t, where)
            elif active:
                eligible, alarm = _directional(p, t, history[i], last_alarm[i], where)
            else:
                eligible, alarm = False, False
            _check(p["triggered"] is alarm and p.get("eligible", eligible) is eligible, where + " alarm")
            if alarm:
                last_alarm[i] = t
                flags.add(i)
            if moved:
                moves.add(i)
            if not shifted:
                period = "before" if t <= 20 else "control"
                metrics[period + "_alarms"] += int(alarm)
                metrics[period + "_eligible"] += int(eligible)
            if t == 21 and shifted:
                people.append(_outcome(i, p, eligible, mapping))
                metrics["eligible_r21"] += int(eligible)
                metrics["ambiguous_r21"] += int(people[-1]["target_ambiguous"] or False)
        if t == 20 and active:
            mapping = frozen_mapping(clients)
        if t == 21:
            metrics["hits_r21"] = len(flags & drift)
            metrics["moves_r21"] = len(moves & drift)
        recluster = method == "mscfl" and t > 1 and bool(flags)
        _check(str(row["reclustered"]) == str(recluster), label + " global reclustering")
        if method == "mscfl":
            _check(not moves or recluster, label + " MSCFL move outside reclustering")
        metrics["moves"] += len(moves)
        metrics["moves_unflagged"] += len(moves - flags)
        metrics["reclusters"] += int(recluster)
        totals = dict(triggered=len(flags), migrated=len(moves), shift_group_triggered=len(flags & drift),
                      shift_group_migrated=len(moves & drift))
        _check(all(int(row[k]) == v for k, v in totals.items()), label + " event totals")
        counts = Counter(str(p["cluster"]) for p in clients.values())
        _check(json.loads(row["cluster_sizes"]) == {str(k): counts[str(k)] for k in range(3 if active else 1)},
               label + " cluster sizes")
        previous = clients
    _check(len(people) == 9, "R21 drift roster")
    group = people if active else []
    metrics.update(_classify(group))
    strict = _classify([p for p in group if not p["target_ambiguous"]])
    metrics.update({"strict_" + k: v for k, v in strict.items()})
    return metrics if active else dict.fromkeys(metrics), people, mapping
