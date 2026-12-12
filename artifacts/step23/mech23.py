"""Step 23 interventions on a byte-verified copy of the Step 21 receive kernel.

Only the declared branch changes are compiled in memory. Unchanged functions
come from the pinned runtime. convert() acts on a caller-owned checkpoint copy.
The experimental policy is class-level metadata and must also be recorded in
the run config. run21.state() hashes model and client state, not policy code.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from textwrap import dedent

import mechanism as frozen
from clusflot.core.server import Upload, _weighted_aggregate

FROZEN = '36684fa68cbaefc7d4dbce3620c42db6493d1c35470fdd01a952ac39666f063f'
_raw = Path(frozen.__file__).read_bytes()
if sha256(_raw).hexdigest() != FROZEN:
    raise ValueError('Step 21 mechanism.py differs from the frozen kernel')
_source = _raw.decode('utf-8')
_CONFIRM = ('confirm2_cross', 'confirm2_margin005')
_NON_SRC = ('min_nonsrc_matched', 'min_nonsrc_all')


def _non_source(rule, t, source, sims, residuals):
    # Every candidate is already freshly evaluated with source first. Calling
    # the same direction comparator reproduces the departure bit, including ties.
    direction = frozen._choose('direction', source, sims, residuals)
    if rule == 'min_nonsrc_matched' and t == 21 and direction == source:
        return source
    return min((k for k in residuals if k != source), key=residuals.__getitem__)


def _confirm(rule, source, sims, previous):
    # A streak confirms the latest proposal, even when it changed identity.
    # The first rejected crossing is still an observed alarm and refresh. No
    # reset is sent, so its score enters the ordinary trailing five observations.
    proposal = frozen._choose('direction', source, sims, {}) if sims else None
    top = sorted(sims.values(), reverse=True)
    margin = top[0] - top[1] if len(top) >= 2 else None
    cross = proposal is not None and proposal != source
    deferred = (cross and previous is None and
                (rule == 'confirm2_cross' or margin < .05))
    target = source if deferred or proposal is None else proposal
    fields = dict(proposal=proposal, margin=margin, previous_target=previous,
                  pending_target=proposal if deferred else None, deferred=deferred,
                  confirmed=cross and previous is not None)
    return target, fields


def _dense_affinity(self, alignment, anchor, reference, origin):
    # Step 18 MatchedServer.affinity. Use all coordinates, including the
    # projected anchor with alpha=1, preserving the historical lerp arithmetic.
    aligned, cache, _ = alignment
    indices = self._direction_indices
    direction = frozen._aligned_update(reference, origin, layer_indices=indices)
    projected = frozen._project_model(reference, anchor, cache, downlink=False, alpha=1.)
    delta = frozen._aligned_update(aligned, projected, layer_indices=indices)
    return (frozen._layer_cosine(delta, direction),
            dict(coordinate_rule='dense', active_dimensions=[v.numel() for v in delta]))


def _replace(src, old, new, expected=1):
    if src.count(old) != expected:
        raise ValueError('Frozen intervention site changed: ' + old)
    return src.replace(old, new)


def _compile(body, name, variant):
    # The namespace is private. The source is the pinned file above plus fixed
    # edits, never an expression taken from a config, user or training record.
    scope = dict(vars(frozen), _non_source=_non_source, _confirm=_confirm,
                 Upload=Upload, _weighted_aggregate=_weighted_aggregate)
    exec(compile(dedent(body), '<mech23.'+variant+'.'+name+'>', 'exec'), scope)
    return scope[name]


@lru_cache(maxsize=None)
def _policy_class(variant, scheduled):
    if variant not in ('base', 'dense', *_CONFIRM, *_NON_SRC):
        raise ValueError('Unknown Step 23 intervention')
    if scheduled is not None and (type(scheduled) is not bool or variant != 'base'):
        raise ValueError('Refresh override applies to the fixed snapshot only')
    if variant == 'base' and scheduled is None:
        return frozen.Mechanism
    attrs = dict(_policy23=variant, _scheduled23=scheduled)
    start = _source.index('    @torch.no_grad()\n    def finish_round(')
    body = _source[start:]
    if scheduled is not None:
        # Keep every other line of finish_round identical for the two arms.
        body = _replace(body, 'scheduled = (tick - 1) % self.cache_period == 0',
                        'scheduled = self._scheduled23')
    if variant == 'dense':
        left = _source.index('    @torch.no_grad()\n    def dispatch(')
        right = _source.index('    def _parts(', left)
        dispatch = _replace(_source[left:right], 'hard_downlink=True', 'hard_downlink=False')
        attrs.update(dispatch=_compile(dispatch, 'dispatch', variant), _affinity=_dense_affinity)
        body = _replace(body, 'sparse=True', 'sparse=False', expected=2)
        body = _replace(body, 'final[i] = (solve(i, dst) if scheduled or alarm else current)[1]',
                        'final[i] = solve(i, dst) if scheduled or alarm else current')
        body = _replace(body, 'uploads[i].model, final[i], history',
                        'uploads[i].model, final[i][1], history')
        body = _replace(body, 'groups[k].append(uploads[i])',
                        'groups[k].append(Upload(final[i][0], uploads[i].samples))')
        body = _replace(body, 'caches[k].append(final[i])', 'caches[k].append(final[i][1])')
        body = _replace(body, '_sparse_aggregate(reference, members, caches[k])',
                        '_weighted_aggregate(reference, members)')
    if variant in _NON_SRC:
        body = _replace(body, 'dst = _choose(self.rule, source, sims, residuals)',
                        'dst = _non_source(self._policy23, round_id, source, sims, residuals)')
        body = _replace(body, 'rule=self.rule,', 'rule=self._policy23,')
        body = _replace(body, "('directional_drift' if self.rule == 'direction'\n"
                        "                                         else 'minimum_residual')",
                        "'minimum_non_source_residual'")
    if variant in _CONFIRM:
        body = _replace(body, '                dst = _choose(self.rule, source, sims, residuals)',
                        "            previous = getattr(self, '_deferred23', {}).get(i)\n"
                        "            dst, decision = _confirm(self._policy23, source, sims, previous)")
        body = _replace(body, 'proxy_reset_queued=alarm,',
                        "proxy_reset_queued=alarm and not decision['deferred'],")
        body = _replace(body, 'rule=self.rule,', 'rule=self._policy23, **decision,')
        body = _replace(body, "rec['triggered']", "rec['proxy_reset_queued']", expected=2)
        body = _replace(body, '        self.completed_round = round_id',
                        "        self._deferred23 = {i: p['pending_target'] for i, p in records.items()\n"
                        "                            if p['deferred']}\n"
                        "        self.completed_round = round_id")
    attrs['finish_round'] = _compile(body, 'finish_round', variant)
    return type(frozen.Mechanism.__name__, (frozen.Mechanism,), attrs)


def convert(server, variant, *, scheduled=None):
    """Install exactly one intervention without changing the checkpoint hash."""
    if type(server) is not frozen.Mechanism or server.partial or server.rule != 'direction':
        raise ValueError('Expected an unmodified full-participation directional server')
    if variant == 'dense' and (server.method != 'clusflot' or server._vision or server.completed_round):
        raise ValueError('Dense HAR must start from the original R1 model')
    if scheduled is not None and (server.method != 'clusflot' or server.completed_round != 20):
        raise ValueError('Snapshot benchmark requires a Unified R20 checkpoint')
    if variant in _NON_SRC and server.completed_round != 20:
        raise ValueError('Non-source routing must fork at R20')
    if scheduled is not None and type(scheduled) is not bool:
        raise TypeError('scheduled must be a bool')
    server.__class__ = _policy_class(variant, scheduled)
    return server
