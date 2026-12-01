"""The winner must follow the contact experiment even when metadata is wrong."""

import unittest

import numpy as np

from pick import initial_state, scene, task_steps
from targets import FrictionOrder, PARTS, match_parts


class FrictionProbeTest(unittest.TestCase):
    def setUp(self):
        self.model = scene()
        fields = {"color": "", "shape": "球", "rank": "最滑"}
        self.balls = match_parts("抓最滑的球", fields)

    def set_contact_friction(self, part_id, value):
        geom = self.model.geom(part_id + "_geom").id
        mask = (self.model.pair_geom1 == geom) | (self.model.pair_geom2 == geom)
        self.assertEqual(np.count_nonzero(mask), 2)
        self.model.pair_friction[mask, :2] = value

    def test_swapped_material_changes_winner(self):
        self.set_contact_friction("A2", .31)
        self.set_contact_friction("B1", .56)
        readings = {}
        steps = task_steps(self.model, initial_state(self.model), self.balls,
                           FrictionOrder("最滑"), PARTS, readings)
        probed = []
        while True:
            try:
                active, phase, _ = next(steps)
            except StopIteration as done:
                target, result = done.value
                break
            if phase == "ProbeResult":
                probed.append(active.id)
            if phase == "Transfer":
                self.assertEqual(len(probed), 4)
        self.assertEqual(probed, ["A1", "A2", "A4", "B1"])
        self.assertEqual(target.id, "A2")
        self.assertAlmostEqual(readings["A2"], .31, delta=.005)
        self.assertAlmostEqual(readings["B1"], .56, delta=.005)
        self.assertAlmostEqual(result["force_N"], 1.8 * .095 * 9.81 / (2 * .31), places=2)
        self.assertTrue(result["ok"])

    def test_equal_measured_friction_does_not_break_ties_by_catalog(self):
        self.set_contact_friction("A1", .31)
        readings = {}
        with self.assertRaisesRegex(ValueError, "无法区分"):
            for _, phase, _ in task_steps(self.model, initial_state(self.model), self.balls,
                                          FrictionOrder("最滑"), PARTS, readings):
                self.assertNotEqual(phase, "Transfer")
        self.assertEqual(len(readings), 4)


if __name__ == "__main__":
    unittest.main()
