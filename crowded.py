"""Three-object grasp planning, physical relocation and matched experiment."""

import argparse
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from random import Random

import mujoco
import numpy as np

from demo import save_csv, smooth
from friction import probe_steps
from pick import DENSE_BAYS, PARK_XY, grasp_steps, in_tray, initial_state, scene, select_measured
from targets import Part


CASES = {"x": "左右受阻", "both": "双向受阻", "open": "两向畅通", "y": "前后受阻"}
STRATEGIES = {"fixed": "固定朝向", "rotate": "旋转避障", "relocate": "主动移障"}
AXES = (0, 90)
PHASES = {"Inspect": "检查夹取空间", "Position": "移动到上方", "Rotate": "高位旋转手腕",
          "Approach": "下降接近", "Close": "闭合", "Lift": "抬升", "Transfer": "搬运",
          "Lower": "下降", "Release": "释放", "Retract": "撤回"}


def layout(case, seed):
    rng = Random(seed)
    x, y = rng.uniform(-.061, -.031), rng.uniform(-.025, .025)
    size = rng.randrange(36, 43)
    target = Part("T", "蓝", "方块", size, 80, .53, .84, x, y)
    parts = [target]
    axes = {"x": (0, 0), "y": (1, 1), "open": (0, 0), "both": (0, 1)}[case]
    sign = rng.choice((-1, 1))
    for i, axis in enumerate(axes):
        diameter = rng.randrange(29, 36)
        gap = rng.uniform(.052, .065) if case == "open" else rng.uniform(.007, .011)
        distance = (size + diameter) / 2000 + gap
        offset = [rng.uniform(-.0015, .0015), rng.uniform(-.0015, .0015)]
        offset[axis] = (sign if i == 0 else -sign) * distance
        parts.append(Part(f"R{i+1}", "红", "球", diameter, 52, .52, .74, x+offset[0], y+offset[1]))
    return tuple(parts)


def finger_paths(model, data, target, angle):
    """XY swept rectangles from fully open to contact during a vertical grasp."""
    axis = angle // 90
    center = data.body(target.id).xpos[:2]
    radius = target.width_mm / 2000
    if target.shape == "方块":
        radius *= np.abs(data.body(target.id).xmat.reshape(3, 3)[axis]).sum()
    pad = model.geom("left_pad").size
    outside = abs(model.body("left_jaw").pos[0]) + pad[0]
    paths = []
    for sign in (-1, 1):
        lo = center.copy() - pad[1]
        hi = center.copy() + pad[1]
        lo[axis] = center[axis] + min(sign * radius, sign * outside)
        hi[axis] = center[axis] + max(sign * radius, sign * outside)
        paths.append((lo, hi))
    return paths


def check_directions(model, data, target, parts):
    blocked = {angle: [] for angle in AXES}
    for angle in AXES:
        paths = finger_paths(model, data, target, angle)
        for other in parts:
            if other == target:
                continue
            body = data.body(other.id)
            radius = other.width_mm / 2000
            for lo, hi in paths:
                # Add 1.5 mm clearance to the swept pad footprint.
                outside = np.maximum(np.maximum(lo - .0015 - body.xpos[:2], body.xpos[:2] - hi - .0015), 0)
                if other.shape == "球":
                    overlaps = np.linalg.norm(outside) <= radius
                else:
                    half_extent = radius * np.abs(body.xmat.reshape(3, 3)[:2]).sum(axis=1)
                    overlaps = np.all(outside <= half_extent)
                if overlaps:
                    blocked[angle].append(other.id)
                    break
    return blocked


class Audit:
    """Observe non-selected objects at every 2 ms step, including during relocation."""

    def __init__(self, model, data, parts):
        self.data = data
        self.body_ids = [model.body(p.id).id for p in parts]
        self.reference = data.xpos[self.body_ids].copy()
        self.indices = {p.id: i for i, p in enumerate(parts)}
        self.geom_names = {model.geom(p.id+"_geom").id: p.id for p in parts}
        self.arm = set()
        for name in ("carriage", "left_jaw", "right_jaw"):
            self.arm.update(np.flatnonzero(model.geom_bodyid == model.body(name).id))
        self.peak = 0.
        self.hit = set()

    def observe(self, active):
        name = active.id if active else None
        shift = np.linalg.norm(self.data.xpos[self.body_ids] - self.reference, axis=1)
        if active:
            shift[self.indices[name]] = 0
        self.peak = max(self.peak, float(max(shift)))
        c = self.data.contact
        for (a,b), index in zip(c.geom, c.efc_address):
            if index < 0 or self.data.efc_force[index] <= .02:
                continue
            for entity, obstacle in ((a,b), (b,a)):
                other = self.geom_names.get(obstacle)
                if other is not None and other != name and (
                        entity in self.arm or (name is not None and self.geom_names.get(entity) == name)):
                    self.hit.add(other)

    def parked(self, part):
        i = self.indices[part.id]
        self.reference[i] = self.data.xpos[self.body_ids[i]].copy()


@dataclass
class View:
    active: Part
    phase: str
    blocked: dict
    angle: int | None = None
    parking: bool = False


def inspect_steps(model, data, part, audit, blocked):
    start = data.body("carriage").xpos.copy()
    finish = data.body(part.id).xpos[:2].copy()
    yaw = float(data.joint("yaw").qpos[0])
    dt = model.opt.timestep
    for step in range(round(1.4 / dt)):
        xy = start[:2] + (finish-start[:2]) * smooth(step*dt, 0, .74)
        data.ctrl[:] = xy[0], .11, -.6, -.6, xy[1], yaw
        mujoco.mj_step(model,data)
        audit.observe(None)
        if step % round(.04/dt) == 0:
            mujoco.mj_forward(model,data)
            yield View(part, "Inspect", blocked)


def carry_steps(model, data, part, parts, audit, angle, blocked, *, tray="tray", drop_xy=None, mu=None):
    steps = grasp_steps(model, data, part, parts, mu, tray=tray, drop_xy=drop_xy,
                        yaw=math.radians(angle), observe=audit.observe)
    while True:
        try:
            phase, _ = next(steps)
        except StopIteration as done:
            return done.value
        yield View(part, phase, blocked, angle, tray != "tray")


class AccessBlocked(ValueError):
    def __init__(self, message, status="stopped"):
        super().__init__(message)
        self.status = status


def next_blocker(model, data, target, parts, moved, parking_names, capacity):
    """Find the first move of a shortest feasible clearance sequence."""
    transferable = {p for p in parts if p != target and p not in moved
                    and not any(in_tray(model, data, p, tray) for tray in ("tray", *parking_names))}
    return clearance_move(target, parts, transferable, capacity,
                          lambda p, remaining: check_directions(model, data, p, remaining))


def clearance_move(target, parts, transferable, capacity, directions):
    """Search arm-accessible removal sequences using the caller's observations."""
    queue = deque([(frozenset(), None)])
    visited = {frozenset()}
    while queue:
        removed, first = queue.popleft()
        remaining = [p for p in parts if p not in removed]
        blocked = directions(target, remaining)
        if not all(blocked.values()):
            return first
        if len(removed) == capacity:
            continue
        # Try objects currently in the target's way before indirect blockers.
        direct = set(blocked[0] + blocked[90])
        for part in sorted(remaining, key=lambda p: p.id not in direct):
            state = removed | {part}
            if part not in transferable or state in visited:
                continue
            approaches = directions(part, remaining)
            angle = next((a for a in AXES if not approaches[a]), None)
            if angle is not None:
                visited.add(state)
                queue.append((state, first or (part, angle, approaches)))
    return None


def approach_steps(model, data, target, parts, strategy, audit, moved, parking_names):
    """Replan at travel height after every physical transfer to a parking bay."""
    while True:
        blocked = check_directions(model, data, target, parts)
        yield from inspect_steps(model, data, target, audit, blocked)
        blocked = check_directions(model, data, target, parts)
        free = [a for a in AXES if not blocked[a]]
        if strategy == "fixed" or free:
            return (0 if strategy == "fixed" else free[0]), blocked
        blockers = "、".join(dict.fromkeys(blocked[0] + blocked[90]))
        if strategy != "relocate":
            raise AccessBlocked(f"{target.id} 的两个夹取方向都被 {blockers} 挡住。")
        free_bays = [name for name in parking_names if all(
            np.any(np.abs(data.body(p.id).xpos[:2] - data.body(name).xpos[:2])
                   > model.geom(name + "_floor").size[:2] + p.width_mm / 2000) for p in parts)]
        if not free_bays:
            raise AccessBlocked(f"{target.id} 被 {blockers} 挡住，暂存盘已满。")
        choice = next_blocker(model, data, target, parts, moved, parking_names, len(free_bays))
        if choice is None:
            raise AccessBlocked(f"{target.id} 被 {blockers} 挡住，现有暂存空间无法腾出安全夹取方向。")
        part, move_angle, approaches = choice
        tray = free_bays[0]
        result = yield from carry_steps(model, data, part, parts, audit, move_angle, approaches, tray=tray)
        if not result["delivered"]:
            raise AccessBlocked(f"{part.id} 未能放稳在暂存盘。", "failed_relocation")
        audit.parked(part)
        moved[part] = tray
        if audit.hit or audit.peak > .003:
            raise AccessBlocked("移障时碰动了其他物体，操作已停止。", "disturbed")


def trial_steps(model, data, parts, strategy):
    target = parts[0]
    audit = Audit(model, data, parts)
    moved = {}
    delivered = False
    angle = None
    try:
        angle, blocked = yield from approach_steps(model, data, target, parts, strategy, audit, moved, ("parking",))
        result = yield from carry_steps(model, data, target, parts, audit, angle, blocked)
        delivered = result["delivered"]
        status = "delivered" if delivered else "failed_grasp"
    except AccessBlocked as exc:
        status = exc.status
    parked = all(in_tray(model, data, p, tray) for p, tray in moved.items())
    clean = delivered and parked and audit.peak <= .003 and not audit.hit
    return dict(status=status, delivered=int(delivered), clean=int(clean), angle_deg=angle,
                moved=" ".join(p.id for p in moved), unintended_contacts=" ".join(sorted(audit.hit)),
                max_unintended_mm=round(1000*audit.peak,3), seconds=round(data.time,3))


def dense_task_steps(model, data, candidates, order, parts, readings):
    """Run one command against the current table state, keeping previous deliveries."""
    audit = Audit(model, data, parts)
    moved = {}
    bays = DENSE_BAYS
    if order:
        for part in candidates:
            angle, blocked = yield from approach_steps(model, data, part, parts, "relocate", audit, moved, bays)
            probe = probe_steps(model, data, part, yaw=math.radians(angle), observe=audit.observe)
            while True:
                try:
                    phase, _ = next(probe)
                except StopIteration as done:
                    readings[part.id] = done.value
                    break
                yield View(part, phase, blocked, angle)
            if audit.hit or audit.peak > .003:
                raise AccessBlocked("试测时其他物体发生扰动，已停止。", "disturbed")
            yield View(part, "ProbeResult", blocked, angle)
        target = select_measured(candidates, order, readings)
    else:
        target = candidates[0]
    center = data.body("tray").xpos[:2]
    slots = (center + (x, y) for y in (-.043, .043, -.129, .129) for x in (-.05, .05))
    drop = next((slot for slot in slots if all(
        np.max(np.abs(data.body(p.id).xpos[:2] - slot)) > .077 for p in parts if p != target)), None)
    if drop is None:
        raise AccessBlocked("目标盘已满，请重新生成或重置场景。")
    angle, blocked = yield from approach_steps(model, data, target, parts, "relocate", audit, moved, bays)
    result = yield from carry_steps(model, data, target, parts, audit, angle, blocked,
                                    drop_xy=drop, mu=readings.get(target.id))
    parked = all(in_tray(model, data, p, tray) for p, tray in moved.items() if p != target)
    result.update(ok=bool(result["delivered"] and parked and not audit.hit and audit.peak <= .003),
                  moved="、".join(p.id for p in moved), neighbor_mm=round(audit.peak * 1000, 1))
    return target, result


def batch(seed, out):
    rows = []
    for index in range(20):
        case = tuple(CASES)[index % len(CASES)]
        trial_seed = seed + index
        parts = layout(case,trial_seed)
        model = scene(parts,wrist=True)
        for strategy in STRATEGIES:
            data = initial_state(model)
            run = trial_steps(model,data,parts,strategy)
            while True:
                try:
                    next(run)
                except StopIteration as done:
                    result = done.value
                    break
            correct_stop = int(case == "both" and result["status"] == "stopped" and
                               not result["unintended_contacts"] and result["max_unintended_mm"] <= 3)
            rows.append(dict(trial=index+1, seed=trial_seed, case=case, strategy=strategy,
                             correct_stop=correct_stop, **result))
    out.mkdir(parents=True,exist_ok=True)
    save_csv(out / "crowded_trials.csv", rows)
    return rows


def summary(rows):
    lines = []
    for strategy, name in STRATEGIES.items():
        group = [r for r in rows if r["strategy"] == strategy]
        free = [r for r in group if r["case"] != "both"]
        blocked = [r for r in group if r["case"] == "both"]
        lines.append(f"{name}：可直抓无扰入盘 {sum(r['clean'] for r in free)}/{len(free)}，"
                     f"双向受阻正确停手 {sum(r['correct_stop'] for r in blocked)}/{len(blocked)}，"
                     f"双向受阻无扰入盘 {sum(r['clean'] for r in blocked)}/{len(blocked)}，"
                     f"误碰 {sum(bool(r['unintended_contacts']) for r in group)}/{len(group)}")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="拥挤料盘的 20 组配对实验")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--no-replay", action="store_true", help="仅保存逐次结果，跳过 GIF 渲染")
    args = parser.parse_args()
    print("\n".join(summary(batch(args.seed,args.out))))
    if not args.no_replay:
        from crowded_view import export_gif
        export_gif("x", args.seed, args.out/"crowded_rotation.gif")
        export_gif("both", args.seed+1, args.out/"crowded_relocation.gif")
