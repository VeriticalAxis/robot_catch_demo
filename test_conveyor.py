"""Regression checks for the moving line and its persistent visual filter."""

import unittest

import mujoco

from conveyor import BeltPlant, SPEED, Sorter, parse_rule
from pick import camera_rgb, in_tray
from vision import Detection


class ConveyorTest(unittest.TestCase):
    def test_visible_filter_and_unsupported_conditions(self):
        ball = Detection("L1", "红", "球", 40.1, 0., .08, .02, .02)
        self.assertTrue(parse_rule("把传送带上的红球都抓到台子上来").accepts(ball))
        self.assertTrue(parse_rule("至少4厘米的红球").accepts(ball))
        self.assertFalse(parse_rule("大于40毫米的红球").accepts(ball))
        self.assertFalse(parse_rule("蓝色方块").accepts(ball))
        for text in ("不要红球", "最滑的球", "红色或者蓝色", ""):
            with self.assertRaises(ValueError):
                parse_rule(text)

    def test_two_receipts_on_a_running_belt(self):
        plant = BeltPlant(7)
        rule = parse_rule("蓝色方块")
        with mujoco.Renderer(plant.model, 440, 880) as renderer:
            sorter = Sorter(plant, lambda: camera_rgb(renderer, plant.data), rule)
            # The green ball entering from the left stays on the belt throughout both picks.
            ball = next(i for i in plant.active if plant.parts[i].color == "绿")
            start_x = plant.data.xpos[plant.ids[ball], 0]
            sorter.advance(17.)
            displacement = plant.data.xpos[plant.ids[ball], 0] - start_x
            self.assertAlmostEqual(displacement, 17 * SPEED, delta=.005)
            self.assertEqual(sorter.picked, 2)
            self.assertGreater(sorter.passed, 0)
            self.assertEqual(sorter.missed, 0)
            placed = [p for p in plant.parts if in_tray(plant.model, plant.data, p)]
            self.assertEqual(len(placed), 2)
            self.assertTrue(all(rule.accepts(p) for p in placed))
