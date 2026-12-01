"""Paired, reproducible evaluation of the RGB and existing state-based workbenches."""

from functools import partial
from pathlib import Path
from random import Random

import mujoco
import numpy as np

from crowded import dense_task_steps
from demo import save_csv
from pick import camera_rgb, camera_transfer, in_tray, initial_state, scene
from targets import dense_layout, random_parts
from vision import VisionSession, match_visual


def finish(generator):
    while True:
        try:
            next(generator)
        except StopIteration as done:
            return done.value


def evaluate(seed):
    rng = Random(seed)
    parts = dense_layout(random_parts(rng), rng)
    model = scene(parts, dense=True)
    target = min((p for p in parts if (p.color, p.shape) == ("蓝", "方块")), key=lambda p: p.width_mm)
    baseline = initial_state(model)
    try:
        _, result = finish(dense_task_steps(model, baseline, [target], None, parts, {}))
        baseline_ok = bool(result["ok"])
    except ValueError:
        baseline_ok = False
    data = initial_state(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 880, 440
    errors = []
    confirmed = False
    reason = ""
    with mujoco.Renderer(model, 440, 880) as renderer:
        camera = VisionSession(lambda: camera_rgb(renderer, data), partial(camera_transfer, model, data))
        try:
            camera.scan()
            # Offline evaluator only. Neither positions nor correspondences enter the policy.
            for found in camera.objects:
                nearest = min(parts, key=lambda p: np.linalg.norm(found.xy - [p.x, p.y]))
                errors.append(1000 * np.linalg.norm(found.xy - [nearest.x, nearest.y]))
            matches = match_visual("最小的蓝色方块", {"rank": "最小", "color": "蓝", "shape": "方块"}, camera.objects)
            if len(matches) == 1:
                _, result = finish(camera.task(matches[0]))
                confirmed = result["ok"]
            else:
                reason = "尺寸无法唯一区分" if matches else "没有可选目标"
        except ValueError as exc:
            reason = str(exc)
    placed = [p.id for p in parts if in_tray(model, data, p)]
    return dict(seed=seed, expected=target.id, baseline_ok=int(baseline_ok),
                detected=len(errors), position_errors_mm=" ".join(f"{e:.3f}" for e in errors),
                camera_confirmed=int(confirmed), delivered=" ".join(placed),
                correct=int(confirmed and placed == [target.id]), wrong=int(any(p != target.id for p in placed)),
                stop_reason=reason)


if __name__ == "__main__":
    rows = [evaluate(seed) for seed in range(50)]
    path = Path(__file__).with_name("results") / "vision_trials.csv"
    path.parent.mkdir(exist_ok=True)
    save_csv(path, rows)
    print("真值模式完成", sum(r["baseline_ok"] for r in rows), "视觉确认且正确入盘", sum(r["correct"] for r in rows),
          "错误物体入盘", sum(r["wrong"] for r in rows), "共", len(rows), "桌")
