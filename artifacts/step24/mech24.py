"""Step 24 changes to the hash-locked full-participation receive path.

Only the confirmation threshold or the R21 destination rule is changed.
The registered classes have the same name as the kernel so a policy switch
on the R20 copy leaves the checkpoint digest unchanged.
"""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FROZEN = '36684fa68cbaefc7d4dbce3620c42db6493d1c35470fdd01a952ac39666f063f'
STEP23 = '23bd2737e89415c0845e63b740e011935440f7b064e933099aa900e8361b3963'
for path, expected in ((HERE/'frozen/mechanism.py', FROZEN), (HERE/'mech23.py', STEP23)):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Changed mechanism source: ' + path.name)
sys.path[:0] = [str(HERE/'frozen'), str(HERE/'frozen/runtime')]
import mech23
from mech23 import frozen

TAU = 'confirm2_frozen_tau'
SWAP = 'r21_nonsrc_then_dir'


def _frozen_tau_receive():
    # Reuse the exact Step 23 cross-cluster proposal and deferral function.
    # The rolling history still receives the initial alarm. Only the next
    # decision for that client uses the cached threshold.
    src = mech23._source
    body = src[src.index('    @torch.no_grad()\n    def finish_round('):]
    edits = (
        ("""            threshold = self._threshold(state.costs)
            eligible = threshold is not None and packet.migration_age >= 3""",
         """            standard_threshold = self._threshold(state.costs)
            frozen_threshold_used = i in self._pending24
            if frozen_threshold_used:
                threshold, previous = self._pending24[i]
                eligible = True
            else:
                threshold, previous = standard_threshold, None
                eligible = threshold is not None and packet.migration_age >= 3"""),
        ("                dst = _choose(self.rule, source, sims, residuals)",
         """            dst, decision = _confirm('confirm2_cross', source, sims, previous)
            decision.update(frozen_threshold_used=frozen_threshold_used,
                            standard_threshold=standard_threshold,
                            expired=frozen_threshold_used and not alarm,
                            same_target=(decision['proposal'] == previous
                                         if decision['confirmed'] else None))"""),
        ("proxy_reset_queued=alarm,", "proxy_reset_queued=alarm and not decision['deferred'],"),
        ("rule=self.rule,", "rule='confirm2_frozen_tau', **decision,"),
        ("rec['triggered']", "rec['proxy_reset_queued']", 2),
        ("        self.completed_round = round_id",
         """        self._pending24 = {i: (p['threshold'], p['proposal'])
                           for i, p in records.items() if p['deferred']}
        self.completed_round = round_id"""),
    )
    for edit in edits:
        body = mech23._replace(body, *edit)
    return mech23._compile(body, 'finish_round', TAU)


def _swap_receive(self, round_id, dispatches, uploads):
    # R21 uses Step 23's exact matched kernel, including its recorded rule.
    # R22 onward calls the unmodified directional implementation.
    receive = _MATCHED if round_id == 21 else frozen.Mechanism.finish_round
    return receive(self, round_id, dispatches, uploads)


_MATCHED = mech23._policy_class('min_nonsrc_matched', None).finish_round
_TAU_CLASS = type('Mechanism', (frozen.Mechanism,), dict(finish_round=_frozen_tau_receive()))
_SWAP_CLASS = type('Mechanism', (frozen.Mechanism,),
                   dict(finish_round=_swap_receive, _policy23='min_nonsrc_matched'))


def convert(server, variant):
    """Set the policy on a caller-owned instance and return the same object."""
    if type(server) is not frozen.Mechanism or server.partial or server.rule != 'direction':
        raise ValueError('Expected the full-participation directional server')
    if variant == 'base':
        return server
    if variant == SWAP:
        if server.completed_round != 20:
            raise ValueError('The single-round swap must fork at R20')
        server.__class__ = _SWAP_CLASS
        return server
    if variant not in (TAU, 'confirm2_cross') or server.completed_round != 0:
        raise ValueError('Confirmation guards start before R1')
    if variant == 'confirm2_cross':
        return mech23.convert(server, variant)
    server.__class__ = _TAU_CLASS
    server._pending24 = {}
    return server
