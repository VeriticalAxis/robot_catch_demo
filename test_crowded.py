"""Contact and geometry regressions for the crowded-tray experiment."""

from dataclasses import replace
from random import Random
import unittest

from crowded import PARK_XY, check_directions, dense_task_steps, in_tray, initial_state, layout, scene, trial_steps
from targets import FrictionOrder, dense_layout, random_parts


class CrowdedTrialTest(unittest.TestCase):
    def run_trial(self, parts, strategy):
        model = scene(parts, wrist=True)
        data = initial_state(model)
        phases = []
        steps = trial_steps(model, data, parts, strategy)
        while True:
            try:
                view = next(steps)
            except StopIteration as done:
                return model, data, phases, done.value
            if view.phase == "Transfer" and (not phases or phases[-1] != view.active.id):
                phases.append(view.active.id)

    def test_wrong_approach_and_actual_wrist_rotation(self):
        parts = layout("x", 42)
        _, _, _, fixed = self.run_trial(parts, "fixed")
        self.assertTrue(fixed["unintended_contacts"])
        model, data, _, rotated = self.run_trial(parts, "rotate")
        self.assertTrue(rotated["clean"])
        self.assertAlmostEqual(float(data.joint("yaw").qpos[0]), 1.5708, delta=.025)
        self.assertTrue(in_tray(model, data, parts[0]))

    def test_relocation_reopens_an_axis(self):
        parts = layout("both", 43)
        _, _, phases, rotate = self.run_trial(parts, "rotate")
        self.assertEqual(rotate["status"], "stopped")
        self.assertEqual(phases, [])
        model, data, phases, active = self.run_trial(parts, "relocate")
        self.assertTrue(active["clean"])
        self.assertEqual(phases, [active["moved"], "T"])
        moved = next(p for p in parts if p.id == active["moved"])
        self.assertTrue(in_tray(model, data, moved, "parking"))
        self.assertTrue(in_tray(model, data, parts[0]))
        self.assertLessEqual(active["max_unintended_mm"], 3)

    def test_occupied_parking_prevents_relocation(self):
        parts = layout("both", 43)
        parts += (replace(parts[1], id="parked", x=PARK_XY[0], y=PARK_XY[1]),)
        _, _, phases, result = self.run_trial(parts, "relocate")
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(phases, [])
        self.assertFalse(result["unintended_contacts"])

    def test_layout_labels_agree_with_geometric_clearance(self):
        expected = {"x": (True, False), "both": (True, True),
                    "open": (False, False), "y": (False, True)}
        for i in range(20):
            case = tuple(expected)[i % 4]
            parts = layout(case, 42 + i)
            model = scene(parts, wrist=True)
            directions = check_directions(model, initial_state(model), parts[0], parts)
            self.assertEqual(tuple(map(bool, directions.values())), expected[case])

    def test_dense_series_retrieves_selected_parts_and_parked_blockers(self):
        rng = Random(2)
        parts = dense_layout(random_parts(rng), rng)
        model = scene(parts, dense=True)
        data = initial_state(model)
        sequence = sorted(parts, key=lambda p: p.id != "A4")
        for index, part in enumerate(sequence, 1):
            run = dense_task_steps(model, data, [part], None, parts, {})
            with self.assertRaises(StopIteration) as finished:
                while True:
                    next(run)
            selected, result = finished.exception.value
            self.assertEqual(selected.id, part.id)
            self.assertTrue(result["ok"], (part.id, result))
            if index == 1:
                self.assertEqual(len(result["moved"].split("、")), 2)
            self.assertEqual(sum(in_tray(model, data, p) for p in parts), index)

    def test_dense_probes_every_candidate_before_final_grasp(self):
        rng = Random(0)
        parts = dense_layout(random_parts(rng), rng)
        model = scene(parts, dense=True)
        data = initial_state(model)
        balls = [p for p in parts if p.shape == "球"]
        readings = {}
        run = dense_task_steps(model, data, balls, FrictionOrder("最滑"), parts, readings)
        with self.assertRaises(StopIteration) as finished:
            while True:
                view = next(run)
                if view.phase == "Transfer" and not view.parking:
                    self.assertEqual(set(readings), {p.id for p in balls})
        target, result = finished.exception.value
        self.assertTrue(result["ok"])
        self.assertEqual(target.id, min(readings, key=readings.get))


if __name__ == "__main__":
    unittest.main()
