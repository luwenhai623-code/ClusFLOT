"""Offline tests for the Step 23A audit. No dataset, model or training library."""
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import mean

import table_a as a


class Validation(unittest.TestCase):
    def test_select_unrounded_and_tie(self):
        scores = {m: {k: [.6]*3 for k in reversed(a.GRID)} for m in a.TUNED}
        scores["subflot"]["val10"][0] += 1.e-8
        self.assertEqual(a.select(scores), {"subflot": .1, "hybrid": 0.})
        scores["hybrid"]["val00"].pop()
        with self.assertRaises(ValueError):
            a.select(scores)

    def test_validation_hashes_and_wrong_choice(self):
        scores = {m: {k: [.6]*3 for k in a.GRID} for m in a.TUNED}
        ledger = {f"har-r{r}-{m}-{k}": {"summary.json": str(r)}
                  for r in a.REPS for m in a.TUNED for k in a.GRID}
        obj = dict(selected=a.select(scores), grid=a.GRID, ledger=deepcopy(ledger),
                   validation_scores=scores, validation_hashes={k: x["summary.json"] for k,x in ledger.items()})
        a.verify_selection(obj, scores, ledger)
        obj["selected"]["hybrid"] = .1
        with self.assertRaises(ValueError):
            a.verify_selection(obj, scores, ledger)
        obj["selected"]["hybrid"] = 0.
        obj["ledger"]["har-r2-hybrid-val01"]["summary.json"] = "bad"
        with self.assertRaises(ValueError):
            a.verify_selection(obj, scores, ledger)

    def test_active_weight_and_cooldown(self):
        p = dict(rho=.75, migration_age=0,
                 training=dict(migration_age=0, gamma_mig=0., rho=.75, samples=65,
                               examples_seen=195, steps=6, loss=1., ce_loss=1., sar_loss=0., sar_weight=0.))
        self.assertEqual(a._training(p, .1, 65, "cooldown"), 0)
        p["training"].update(sar_weight=.075)
        with self.assertRaises(ValueError):
            a._training(p, .1, 65, "wrong gamma")
        p["migration_age"] = 3
        p["training"].update(migration_age=3, gamma_mig=1.)
        self.assertEqual(a._training(p, .1, 65, "active"), 1)

    def test_pairs_preserve_replicate_as_unit(self):
        rows = [dict(rep=r, setting=m, scenario="abrupt", run=f"{r}-{m}", lock_sha256=str(r),
                     initial_model_sha256=str(r), **{k: r if m == "A" else 0 for k in a.METRICS})
                for m in ("A","B") for r in (2,1,0)]
        pairs = a.pairs(rows, [("A","B")])
        stats = a.summarize(pairs, paired=True)
        self.assertEqual([p["r40_all_post_pp"] for p in pairs], [0,1,2])
        self.assertEqual(stats[0]["std"], 1)
        rows[0]["lock_sha256"] = "different"
        with self.assertRaises(ValueError):
            a.pairs(rows, [("A","B")])

    def test_archived_counts_and_default(self):
        runner = a.Replay(Path(__file__).resolve().parent)
        with self.assertRaisesRegex(ValueError, "before validation"):
            runner.cell(0,"subflot","base",1.,True)
        # Isolated archive regression, with no grid input or choice in this test.
        scores = []
        for r in a.REPS:
            folder = runner.root/"frozen/results"/f"har-r{r}-subflot-base"
            stats, _, _, _ = a._replay(runner.mod, folder, runner.plans[r], runner.sizes["test"],
                                       "subflot", 1., False)
            scores.append(stats["r40_all_post_pct"])
            self.assertEqual(stats["sar_weight_nonzero"], 880)
            self.assertEqual(stats["total_emd"], 4740)
        self.assertAlmostEqual(mean(scores), 53.08, places=2)


if __name__ == "__main__":
    unittest.main()
