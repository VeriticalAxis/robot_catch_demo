"""The planner must follow pixels, including missing or failed placements."""

from functools import partial
from random import Random
import unittest

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from pick import camera_rgb, camera_transfer, in_tray, initial_state, scene
from targets import dense_layout, random_parts
from vision import VisionSession, detect, directions, match_visual
from vision_eval import finish


def blue_square(u):
    frame = Image.new("RGB", (880, 440), "#404040")
    ImageDraw.Draw(frame).rectangle((u-20, 199, u+19, 238), fill="#2255ee")
    return np.asarray(frame)


class VisionTest(unittest.TestCase):
    def test_target_comes_from_pixels_and_failed_drop_is_visible(self):
        for u in (390, 470):
            frame = blue_square(u)
            motions = []

            def transfer(xy, *args):
                motions.append(xy)
                yield "Transfer"

            eye = VisionSession(lambda: frame, transfer)
            eye.scan()
            self.assertEqual(len(eye.objects), 1)
            selected, = match_visual("最小的蓝色方块", {"shape": "方块", "color": "蓝", "rank": "最小"}, eye.objects)
            with self.assertRaisesRegex(ValueError, "预期位置"):
                finish(eye.task(selected))
            self.assertAlmostEqual(motions[0][0], (u - 440) / 1000, places=4)
            self.assertFalse(eye.visible)

    def test_merged_shapes_and_unobservable_mass(self):
        frame = blue_square(440).copy()
        frame[230:267, 452:487] = [34, 85, 238]
        with self.assertRaisesRegex(ValueError, "轮廓"):
            detect(frame)
        with self.assertRaisesRegex(ValueError, "材料属性"):
            match_visual("最重的球", {"shape": "球", "color": "", "rank": "最重"}, [])

    def test_rearranges_and_picks_again_from_fresh_rgb(self):
        rng = Random(42)
        parts = dense_layout(random_parts(rng), rng)
        model = scene(parts, dense=True)
        model.vis.global_.offwidth, model.vis.global_.offheight = 880, 440
        data = initial_state(model)
        with mujoco.Renderer(model, 440, 880) as renderer:
            eye = VisionSession(lambda: camera_rgb(renderer, data), partial(camera_transfer, model, data))
            eye.scan()
            self.assertEqual(len(eye.objects), 8)
            blocked = next(p for p in eye.objects if all(directions(p, eye.objects).values()))
            blue, = match_visual("蓝色方块", {"shape": "方块", "color": "蓝", "rank": ""}, eye.objects)
            self.assertNotEqual(blocked.id, blue.id)
            for i, p in enumerate((blocked, blue), 1):
                original = min(parts, key=lambda truth: np.linalg.norm(p.xy - [truth.x, truth.y]))
                _, result = finish(eye.task(p))
                self.assertTrue(result["ok"])
                if i == 1:
                    self.assertTrue(result["moved"])
                self.assertTrue(in_tray(model, data, original))
                self.assertEqual(sum(in_tray(model, data, part) for part in parts), i)


if __name__ == "__main__":
    unittest.main()
