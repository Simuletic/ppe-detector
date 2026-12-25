# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
from copy import deepcopy

from simuletic_ppe.baseline import review as original
from tests.test_worker import *

brim = gear("hardhat", 159, 201, 43, 45)


def outcome(*objects, people=None, weak=()):
    frame = dict(people=people or [pose()], detections=objects, weak_shells=weak)
    copy = deepcopy(frame)
    rows = review(frame)
    assert frame == copy
    return rows[0]


class Brim(unittest.TestCase):
    def test_new(self):
        self.assertEqual(
            original(dict(people=[pose()], detections=[bare, brim]))[0]["helmet"],
            "no_helmet",
        )
        r = outcome(bare, brim, wrong)
        self.assertEqual(
            (r["helmet"], r["review_issues"], r["evidence_indices"]["held"]),
            ("in_hand", ["in_hand", "no_vest"], [1]),
        )

    def test_spare_to_side(self):
        self.assertEqual(
            outcome(bare, gear("hardhat", 191, 157, 42, 45))["helmet"], "no_helmet"
        )

    def test_head_needed(self):
        self.assertEqual(outcome(brim)["helmet"], "unknown")

    def test_head_protected(self):
        self.assertEqual(outcome(hat, brim)["helmet"], "on_head")

    def test_competing(self):
        self.assertEqual(
            outcome(bare, brim, people=[pose(), pose(110)])["helmet"], "no_helmet"
        )

    def test_missing_elbow(self):
        p = pose()
        p["joints"][8][2] = 1
        self.assertEqual(outcome(bare, brim, people=[p])["helmet"], "no_helmet")

    def test_angle(self):
        p = pose()
        p["joints"][8] = [150, 198, 9]
        self.assertEqual(outcome(bare, brim, people=[p])["helmet"], "no_helmet")

    def test_weak(self):
        support = dict(gear("hardhat", 136, 149, 35, 38), score=0.17)
        r = outcome(bare, weak=[support])
        self.assertEqual(r["helmet"], "no_helmet")
        self.assertEqual(len(r["carry_review"]), 1)
        self.assertFalse(r["evidence_indices"]["held"])
        self.assertFalse(outcome(hat, weak=[support])["carry_review"])

    def test_both(self):
        self.assertEqual(outcome(hat, bare, brim)["helmet"], "unknown")

    def test_scale(self):
        for factor in [0.45, 3.0]:
            p = pose()
            p["box"] = [x * factor for x in p["box"]]
            for v in p["joints"]:
                v[0] *= factor
                v[1] *= factor
            items = [
                dict(o, box_xyxy=[x * factor for x in o["box_xyxy"]])
                for o in [bare, brim]
            ]
            self.assertEqual(outcome(*items, people=[p])["helmet"], "in_hand")


if __name__ == "__main__":
    unittest.main()
