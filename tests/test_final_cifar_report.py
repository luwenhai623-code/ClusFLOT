"""Small offline tests for detector audit semantics and ambiguous migration labels."""
from copy import deepcopy
import unittest

from scripts.day4_final_cifar_report import check_detector, frozen_mapping, parse_csv_value


class FinalCifarReportTests(unittest.TestCase):
    def test_mscfl_uses_previous_hamming_without_clusflot_cooldown(self):
        state = {"1": None}
        for number, distance, threshold, flag in ((1, None, None, False), (2, 2, None, False), (3, 3, 2.2, True)):
            person = {"rho": 0.5, "mask_bits": 480, "hamming_distance": distance,
                      "threshold": threshold, "triggered": flag}
            self.assertEqual(check_detector("mscfl", {"1": person}, {}, {}, state, number), 0)
        person["threshold"] = 100
        with self.assertRaisesRegex(AssertionError, "previous-Hamming"):
            check_detector("mscfl", {"1": person}, {}, {}, state, 4)

    def test_clusflot_history_reset_age_and_emd_accounting(self):
        history, resets = {"1": []}, {"1": None}
        for number in range(1, 9):
            age = 3 if number < 7 else number - 7
            cost = 0.5 if number < 6 else 1.0
            threshold = 0.58 if number == 6 else None
            flag = number == 6
            person = {"migration_age": age, "dispatch_alpha": 0.9 if age == 0 else 0.7,
                      "threshold": threshold, "cost": cost, "transport_cost": 2 * cost - 1,
                      "direction_cosine": 0.0, "triggered": flag, "migrated": flag,
                      "source_cluster": 0 if number <= 6 else 1, "cluster": 0 if number < 6 else 1,
                      "candidate_similarities": {"0": 0.0, "1": 0.5, "2": 0.1} if flag else {},
                      "direction_diagnostic": {"layer_cosines": [0.0, 0.0, 0.0]},
                      "direction_reference_diagnostic": {"type": "initial_model_fallback" if number == 1 else "cluster_mean",
                                                         "cluster_count": 1 if number == 1 else 3, "frozen_before_aggregation": True}}
            solves = check_detector("clusflot", {"1": person}, history, resets, {}, number)
            self.assertEqual(solves, 4 if number == 1 else 12 if number == 6 else 0)
        self.assertEqual(resets["1"], 7)
        self.assertEqual(history["1"], [1.0, 1.0])

    def test_frozen_matching_excludes_ties_instead_of_inventing_targets(self):
        people = {str(i): {"cluster": i // 3, "label_offset": i % 3} for i in range(9)}
        mapping = frozen_mapping(people)
        self.assertEqual(mapping["number_of_optimal_assignments"], 6)
        self.assertTrue(all(mapping["target_ambiguous"].values()))
        pure = {str(i): {"cluster": i // 3, "label_offset": (i // 3 + 1) % 3} for i in range(9)}
        mapping = frozen_mapping(pure)
        self.assertFalse(any(mapping["target_ambiguous"].values()))
        self.assertEqual(mapping["rotation_to_target_cluster"], {"0": 2, "1": 0, "2": 1})

    def test_no_detector_rejects_any_synthetic_trigger(self):
        person = {"triggered": False, "migrated": False, "cluster": 0, "source_cluster": 0}
        self.assertEqual(check_detector("subflot", {"1": person}, {}, {}, {}, 1), 240)
        bad = deepcopy(person)
        bad["triggered"] = True
        with self.assertRaisesRegex(AssertionError, "no detector"):
            check_detector("heterofl", {"1": bad}, {}, {}, {}, 1)

    def test_csv_typed_values_preserve_booleans_null_and_cluster_dict(self):
        self.assertIs(parse_csv_value("False"), False)
        self.assertIsNone(parse_csv_value(""))
        self.assertEqual(parse_csv_value('{"0": 10}'), {"0": 10})


if __name__ == "__main__":
    unittest.main()
