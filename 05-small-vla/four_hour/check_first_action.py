"""Recompute the first seven-dimensional command of an archived official trial."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from learned.numpy_flow import Policy


def main():
    root = Path(__file__).resolve().parent
    trial_dir = (
        root / "eval/runs/poseflow01-16000-compact/official"
        / "open_the_top_drawer_and_put_the_bowl_inside"
    )
    trial = json.loads((trial_dir / "trial-00.json").read_text(encoding="utf-8"))
    policy = Policy(root / "learned/runs/poseflow01-compact")
    policy.reset(trial["instruction"])
    with Image.open(trial_dir / trial["pictures"]["start"]["file"]) as image:
        rgb = np.asarray(image.convert("RGB"))
    with np.load(trial_dir / trial["trace"], allow_pickle=False) as trace:
        predicted = policy.predict(rgb, trace["query_state"][0])[0]
        expected = trace["action"][0]
    np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-5)
    print("First action matches the recorded command:", predicted)


if __name__ == "__main__":
    main()
