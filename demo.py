"""MuJoCo paired experiment: fixed versus load-dependent grip force."""

import argparse
import csv
import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


MODEL_PATH = Path(__file__).with_name("gripper.xml")
BIN_X = 0.18
LIFT = 0.115
END = 4.2
FIXED_FORCE = 1.5
MAX_FORCE = 12.0


def make_model(mass, friction):
    tree = ET.parse(MODEL_PATH)
    tree.find(".//geom[@name='block']").set("mass", str(mass))
    for pair in tree.findall("./contact/pair"):
        pair.set("friction", f"{friction} {friction} .005 .0001 .0001")
    return mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))


def smooth(t, start, end):
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


def command(t, force):
    if t < 0.5:
        return "Approach", 0, .10 * (1 - smooth(t, 0, .5)), -0.6
    if t < 1.0:
        return "Close", 0, 0, force
    if t < 1.9:
        return "Lift", 0, LIFT * smooth(t, 1.0, 1.6), force
    if t < 2.7:
        return "Transfer", BIN_X * smooth(t, 1.9, 2.7), LIFT, force
    if t < 3.2:
        return "Lower", BIN_X, LIFT - (LIFT - .035) * smooth(t, 2.7, 3.2), force
    if t < 3.55:
        return "Release", BIN_X, .035, -1.0
    return "Retract", BIN_X, .035 + .08 * smooth(t, 3.55, 3.95), -1.0


@dataclass
class Frame:
    time: float
    phase: str
    qpos: np.ndarray
    height: float
    normal: tuple


def run_trial(model, force):
    data = mujoco.MjData(model)
    data.qpos[model.joint("height").qposadr[0]] = .10
    mujoco.mj_forward(model, data)
    block = model.geom("block").id
    pads = {model.geom("left_pad").id: 0, model.geom("right_pad").id: 1}
    part_id = model.body("part").id
    wrench = np.zeros(6)
    frames = []
    grip_samples = []
    bin_samples = []
    sample_every = round(.04 / model.opt.timestep)
    for step in range(round(END / model.opt.timestep)):
        phase, x, height, squeeze = command(step * model.opt.timestep, force)
        data.ctrl[:] = x, height, squeeze, squeeze
        mujoco.mj_step(model, data)
        if (step + 1) % sample_every:
            continue
        # Bring Cartesian poses and contact forces to the recorded qpos timestamp.
        mujoco.mj_forward(model, data)
        normals = [0.0, 0.0]
        for index, contact in enumerate(data.contact):
            g1, g2 = contact.geom
            if block not in (g1, g2):
                continue
            other = g2 if g1 == block else g1
            if other in pads:
                mujoco.mj_contactForce(model, data, index, wrench)
                normals[pads[other]] += max(0.0, wrench[0])
        px, py, pz = data.xpos[part_id]
        rise = float(pz - .020)
        now = (step + 1) * model.opt.timestep
        frames.append(Frame(now, phase, data.qpos.copy(), rise, tuple(normals)))
        if 1.68 <= now <= 1.88:
            grip_samples.append(rise >= .08 and min(normals) > .05)
        if now >= 3.8:
            # Project the rotated cube's half extents onto world axes.
            extent = .020 * np.abs(data.xmat[part_id].reshape(3, 3)).sum(axis=1)
            inside = abs(px - BIN_X) + extent[0] <= .065 and abs(py) + extent[1] <= .055
            on_floor = abs(pz - extent[2] - .008) < .002
            bin_samples.append(inside and on_floor and max(normals) < .05)
    lifted = bool(grip_samples) and all(grip_samples)
    delivered = lifted and bool(bin_samples) and all(bin_samples)
    result = {
        "lifted": int(lifted), "delivered": int(delivered),
        "max_rise_mm": round(max(0.0, max(f.height for f in frames)) * 1000, 1),
        "outcome": "delivered" if delivered else "lost_during_transfer" if lifted else "lift_failed",
    }
    return result, frames


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=20, help="number of matched pairs")
    parser.add_argument("--mass", type=float, help="fixed block mass in kg")
    parser.add_argument("--friction", type=float, help="fixed finger/block friction coefficient")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--no-replay", action="store_true", help="skip GIF rendering")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    for name in ("mass", "friction"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name} must be finite and positive")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    representative = None
    found_contrast = False
    for trial in range(1, args.trials + 1):
        mass = args.mass if args.mass is not None else round(rng.uniform(.07, .23), 4)
        mu = args.friction if args.friction is not None else round(rng.uniform(.20, .75), 4)
        model = make_model(mass, mu)
        load_force = min(MAX_FORCE, 1.65 * mass * 9.81 / (2 * mu))
        pair = []
        for method, force in (("fixed", FIXED_FORCE), ("load_based", load_force)):
            result, frames = run_trial(model, force)
            row = dict(seed=args.seed, trial=trial, method=method, mass_kg=mass,
                       friction=mu, force_per_jaw_N=round(force, 4), **result)
            rows.append(row)
            pair.append((row, frames))
        contrast = pair[0][0]["delivered"] == 0 and pair[1][0]["delivered"] == 1
        if representative is None or (contrast and not found_contrast):
            representative = model, pair
            found_contrast = contrast
    save_csv(args.out / "trials.csv", rows)
    model, pair = representative
    trace = []
    for row, frames in pair:
        for f in frames:
            trace.append(dict(trial=row["trial"], method=row["method"], time_s=round(f.time, 3),
                              phase=f.phase, rise_mm=round(1000 * f.height, 2),
                              left_normal_N=round(f.normal[0], 3), right_normal_N=round(f.normal[1], 3)))
    save_csv(args.out / "replay_trace.csv", trace)
    for name in ("fixed", "load_based"):
        selected = [r for r in rows if r["method"] == name]
        print(f"{name:>10}  lifted {sum(r['lifted'] for r in selected)}/{args.trials}"
              f"  delivered {sum(r['delivered'] for r in selected)}/{args.trials}")
    if not args.no_replay:
        from replay import save_replay
        save_replay(model, pair, args.out / "replay.gif")
    print(f"Trial {pair[0][0]['trial']} selected for trace. Results: {args.out.resolve()}")


if __name__ == "__main__":
    main()
