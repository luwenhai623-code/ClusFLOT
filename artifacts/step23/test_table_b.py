"""Regression tests for R20 matching, independent alarm replay and denominator choices."""
import unittest
from pathlib import Path

import table_b as b


class Routing(unittest.TestCase):
    def test_keep_source_on_tie_only_in_matched_r21(self):
        sims = {"0": .8, "1": .2, "2": .8}
        costs = {"0": .5, "1": .1, "2": .01}
        self.assertEqual(b.decide("base", 21, 2, sims, costs), 2)
        self.assertEqual(b.decide(b.MATCH, 21, 2, sims, costs), 2)
        self.assertEqual(b.decide(b.ALL, 21, 2, sims, costs), 1)
        self.assertEqual(b.decide(b.MATCH, 22, 2, sims, costs), 1)
        self.assertEqual(b.decide("stay", 21, 2, sims, costs), 2)
        self.assertEqual(b.decide(b.ALL, 20, 2, sims, costs), 2)
        with self.assertRaises(ValueError):
            b.decide(b.ALL, 21, 2, sims, {"0": .5,"1": .1})

    def test_matched_move_indices_not_merely_counts(self):
        rec = dict(fingerprints={"x":"abc"})
        people = [dict(client=i, alarm=True, move=i==0) for i in range(2)]
        swapped = [dict(p, move=not p["move"]) for p in people]
        with self.assertRaisesRegex(ValueError, "departure set"):
            b._same_fork(rec, rec, people, swapped, b.MATCH, "mismatch")
        with self.assertRaisesRegex(ValueError, "hashes"):
            b._same_fork(rec, dict(fingerprints={"x":"changed"}), people, people, b.MATCH, "hash")
        b._same_fork(rec, rec, people, people, b.MATCH, "ok")

    def test_domain_mapping_and_tie_warning(self):
        self.assertEqual(b.mapping([(1,0), (2,1), (0,2)] * 10)["target_by_domain"], [1,2,0])
        ties = b.mapping([(k,d) for k in range(3) for d in range(3)])
        self.assertEqual(ties["optimal_count"], 6)
        self.assertEqual(ties["target_by_domain"], [0,1,2])
        self.assertTrue(all(ties["ambiguous_by_domain"]))

    def test_archived_paired_controls(self):
        root = Path(__file__).resolve().parent
        meta = b._load_checks(root)
        refs = b.read(root/"reference23.json")
        for ds, expected in (("har", (8,9,3)), ("cifar", (5,7,1))):
            key = ds+"-r0-clusflot-base"
            base, rounds, rec = b._trajectory(root,meta,ds,"clusflot",0,"base",refs[key])
            target = b.mapping([(p["dst"],p["domain"]) for p in base[20].values()])
            stats, clients = b._diagnose(base,rounds,target)
            self.assertEqual((stats["r21_shift_arrived"],stats["r21_shift_need"],
                              stats["r21_40_control_moves"]), expected)
            self.assertEqual(stats["r21_shift_wrong_exit"], 0)
            self.assertEqual(b._departures(clients), refs[key]["departures"])
            self.assertAlmostEqual(stats["r22_control_pre_pct"], 100*rounds[21]["control_pre"])
            self.assertAlmostEqual(stats["r22_40_all_pre_pct"],
                                   100*sum(x["all_pre"] for x in rounds[21:])/19)
            stay, rs, ctl = b._trajectory(root,meta,ds,"clusflot",0,"stay",refs[key])
            ss, people = b._diagnose(stay,rs,target)
            b._same_fork(rec,ctl,clients,people,"stay",key)
            self.assertEqual(ss["r21_shift_arrived"],0)
            self.assertEqual(ss["r21_40_control_moves"],0)


if __name__ == "__main__":
    unittest.main()
