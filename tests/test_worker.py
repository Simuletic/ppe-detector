# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
import unittest

from simuletic_ppe.worker import review


def pose(shift=0):
    # Synthetic keypoints for tests of logic, in pixels.
    pts = (
        [(100, 50)] * 5
        + [
            (70, 85),
            (130, 85),
            (57, 119),
            (143, 119),
            (49, 160),
            (151, 160),
            (78, 176),
            (122, 176),
        ]
        + [(100, 230)] * 4
    )
    return dict(
        box=[25 + shift, 10, 175 + shift, 280],
        joints=[[x + shift, y, 8] for x, y in pts],
    )


def gear(c, x, y, u=41, v=33):
    return {
        "box_xyxy": [x - u / 2, y - v / 2, x + u / 2, y + v / 2],
        "class": c,
        "score": 0.92,
    }


hat = gear("hardhat", 100, 37)
held = gear("hardhat", 161, 173)
bare = gear("no_hardhat", 98, 48)
jacket = gear("vest", 101, 129, 71, 79)
wrong = gear("no_vest", 101, 129, 71, 79)


def single(*objects):
    r = review(dict(people=[pose()], detections=objects))[0]
    return r["helmet"], r["vest"]


class Checks(unittest.TestCase):
    def test_on(self):
        self.assertEqual(single(hat, jacket), ("on_head", "on"))

    def test_held(self):
        self.assertEqual(single(bare, held, wrong), ("in_hand", "off"))

    def test_bare(self):
        self.assertEqual(single(bare, wrong), ("no_helmet", "off"))

    def test_spare(self):
        self.assertEqual(single(hat, held), ("on_head", "unknown"))

    def test_unseen(self):
        self.assertEqual(single(held), ("unknown", "unknown"))

    def test_conflict(self):
        self.assertEqual(single(hat, bare, jacket, wrong), ("unknown", "unknown"))

    def test_no_detections(self):
        self.assertEqual(single(), ("unknown", "unknown"))

    def test_occlusion(self):
        p = pose()
        for k in p["joints"][:5]:
            k[2] = 0
        self.assertEqual(
            review(dict(people=[p], detections=[hat]))[0]["helmet"], "unknown"
        )

    def test_shared(self):
        r = review(dict(people=[pose(2), pose(-2)], detections=[hat, jacket]))
        self.assertTrue(
            all(w["helmet"] == "unknown" and w["vest"] == "unknown" for w in r)
        )

    def test_floor(self):
        self.assertEqual(
            single(bare, gear("hardhat", 105, 270)), ("no_helmet", "unknown")
        )

    def test_nearby(self):
        r = review(
            dict(
                people=[pose(), pose(155)],
                detections=[hat, gear("no_hardhat", 252, 49), jacket],
            )
        )
        self.assertEqual(
            [(w["helmet"], w["vest"]) for w in r],
            [("on_head", "on"), ("no_helmet", "unknown")],
        )


if __name__ == "__main__":
    unittest.main()
