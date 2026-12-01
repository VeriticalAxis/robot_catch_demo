"""Regression test for rendering a replacement scene in the Tk workbench."""

import tkinter as tk
import unittest

import mujoco
import numpy as np
from PIL import ImageTk

from pick_gui import PickWindow
from pick import camera_rgb


class SceneRenderingTest(unittest.TestCase):
    def test_side_view_shows_height_and_keeps_raw_camera_input(self):
        root = tk.Tk()
        root.attributes("-alpha", 0)
        app = PickWindow(root, vision=True)
        self.addCleanup(app.close)
        app.rng.seed(42)
        app.generate()
        root.update()
        self.assertTrue(app.side_canvas.winfo_ismapped())
        app.annotations.set(False)
        heights = []
        frames = []
        for z in (.0, .115):
            app.data.joint("height").qpos[0] = z
            mujoco.mj_forward(app.model, app.data)
            app.draw()
            heights.append(app.side_camera.lookat[2])
            frames.append(np.asarray(app.side_image))
            self.assertIn(f"离桌 {1000*z+3:.0f} mm", app.side_readout.get())
            self.assertIn("开口 86 mm", app.side_readout.get())
            # The GPU can round a color channel differently on consecutive renders.
            np.testing.assert_allclose(np.asarray(app.image), camera_rgb(app.renderer, app.data), atol=1, rtol=0)
        self.assertEqual(*heights)
        self.assertGreater(np.mean(np.any(frames[0] != frames[1], axis=2)), .05)
        app.show_side.set(False)
        app.change_views()
        root.update()
        self.assertFalse(app.side_canvas.winfo_ismapped())
        self.assertEqual(len(app.vision.objects), 8)

    def test_scene_buttons_keep_the_3d_image_visible(self):
        root = tk.Tk()
        root.attributes("-alpha", 0)
        app = PickWindow(root)
        self.addCleanup(app.close)
        app.rng.seed(42)
        root.deiconify()
        root.update()
        for button in (None, app.generate_button, app.shuffle_button,
                       app.generate_button, app.shuffle_button):
            if button is not None:
                previous = app.parts
                button.invoke()
                self.assertNotEqual(previous, app.parts)
            with self.subTest(action=button.cget("text") if button else "initial"):
                self.assertIsNotNone(app.photo)
                frame = np.asarray(ImageTk.getimage(app.photo).convert("RGB"))
                # White labels survive the bug. Count saturated object and tray pixels.
                colored = np.ptp(frame, axis=2) > 45
                self.assertGreater(colored.mean(), .008, "3D objects and tray disappeared")


if __name__ == "__main__":
    unittest.main()
