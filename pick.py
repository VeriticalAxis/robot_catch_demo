"""Select one of eight simulated objects by a Chinese instruction."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from demo import BIN_X, END, MAX_FORCE, MODEL_PATH, command, smooth
from friction import probe_steps
from targets import COLORS, FRICTION_RANK, PARTS, resolve_request


TRAY_XY = np.array([.25, 0.0])
PARK_XY = np.array([-.235, .09])
DENSE_BAYS = ("parking",) + tuple(f"parking{i}" for i in range(2, 9))
PARK_SLOTS = tuple((x, y) for x in (-.219, -.321) for y in (.044, -.044, .132, -.132))
GOAL_SLOTS = tuple((x, y) for y in (-.043, .043, -.129, .129) for x in (.20, .30))
CAMERA_HEIGHT_M = .44  # vertical field of the calibrated overhead orthographic image
HOME_XY = np.array([-.045, -.19])
PREP = .85


def scene(parts=PARTS, *, wrist=False, dense=False, fixture=None):
    root = ET.parse(MODEL_PATH).getroot()
    world = root.find("worldbody")
    ET.SubElement(world, "camera", name="vision", pos="0 0 .75", xyaxes="1 0 0 0 1 0",
                  orthographic="true", fovy=str(CAMERA_HEIGHT_M))
    world.remove(world.find("body[@name='part']"))
    world.find("body[@name='tray']").set("pos", f"{TRAY_XY[0]} {TRAY_XY[1]} 0")
    world.find("camera").attrib.update(pos=".035 -.67 .64", xyaxes="1 0 0 0 .65 .76", fovy="36")
    carriage = world.find("body[@name='carriage']")
    ET.SubElement(carriage, "joint", name="cross", type="slide", axis="0 1 0", damping="2")
    ET.SubElement(root.find("actuator"), "position", name="y_servo", joint="cross", kp="1200", kv="30")
    if wrist or dense:
        ET.SubElement(carriage, "joint", name="yaw", type="hinge", axis="0 0 1", damping=".012")
        ET.SubElement(root.find("actuator"), "position", name="wrist_servo", joint="yaw", kp="2", kv=".09")
        parking = deepcopy(world.find("body[@name='tray']"))
        parking.attrib.update(name="parking", pos=f"{PARK_XY[0]} {PARK_XY[1]} 0")
        parking.find("geom[@name='tray_floor']").set("name", "parking_floor")
        for geom in parking.findall("geom"):
            geom.set("rgba", ".51 .37 .24 1")
        world.append(parking)
        if dense:
            # Shared staging surface with eight separately addressable floor cells.
            world.remove(parking)
            for name, (x, y) in zip(DENSE_BAYS, PARK_SLOTS):
                cell = ET.SubElement(world, "body", name=name, pos=f"{x} {y} 0")
                shade = ".48 .34 .23 1" if (x < -.27) == (y in (.044, -.132)) else ".54 .40 .28 1"
                ET.SubElement(cell, "geom", name=name + "_floor", type="box", pos="0 0 .004",
                              size=".051 .044 .004", rgba=shade)
                for axis, sign in ((0, 1 if x > -.27 else -1), (1, np.sign(y))):
                    if axis == 1 and abs(y) < .13:
                        continue
                    # The open fingertip overhangs an edge slot while regrasping.
                    pos = f"{sign * .054} 0 .0045" if axis == 0 else f"0 {sign * .047} .0045"
                    size = ".003 .044 .0045" if axis == 0 else ".051 .003 .0045"
                    ET.SubElement(cell, "geom", type="box", pos=pos, size=size, rgba=".59 .44 .30 1")
            # Eight separated drop positions share one receiving tray.
            for geom in world.find("body[@name='tray']").findall("geom"):
                for attr in ("pos", "size"):
                    xyz = np.fromstring(geom.get(attr), sep=" ") * [1.55, 3.2, 1.]
                    if geom.get("name") != "tray_floor":
                        xyz[2] = .0045
                    geom.set(attr, " ".join(map(str, xyz)))
        world.find("camera").attrib.update(pos="0 -.48 .68", xyaxes="1 0 0 0 .80 .60", fovy="34")
    contact = root.find("contact")
    contact.clear()
    for p in parts:
        r = p.width_mm / 2000
        body = ET.SubElement(world, "body", name=p.id, pos=f"{p.x} {p.y} {r}")
        ET.SubElement(body, "freejoint")
        is_ball = p.shape == "球"
        geom = p.id + "_geom"
        material = f".012 {p.damping}"
        ET.SubElement(body, "geom", name=geom, type="sphere" if is_ball else "box",
                      size=str(r) if is_ball else f"{r} {r} {r}", mass=str(p.mass_g / 1000),
                      rgba=COLORS[p.color] + " 1", solref=material, priority="1",
                      friction=f"{p.mu} .005 .0001")
        for pad in ("left_pad", "right_pad"):
            # A finite fingertip patch resists twisting of a sphere about the pinch axis.
            ET.SubElement(contact, "pair", geom1=pad, geom2=geom, condim="4" if is_ball else "3",
                          friction=f"{p.mu} {p.mu} .005 .0001 .0001", solref=material)
    if fixture is not None:
        fixture(world)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def in_tray(model, data, part, tray="tray"):
    body = data.body(part.id)
    radius = part.width_mm / 2000
    extent = np.full(3, radius)
    if part.shape == "方块":
        extent = radius * np.abs(body.xmat.reshape(3, 3)).sum(axis=1)
    floor = model.geom(tray + "_floor")
    horizontal = np.abs(body.xpos[:2] - data.body(tray).xpos[:2]) + extent[:2]
    return (np.all(horizontal <= floor.size[:2]) and
            abs(body.xpos[2] - extent[2] - 2 * floor.size[2]) < .002)


def initial_state(model):
    data = mujoco.MjData(model)
    for name, position in zip(("travel", "cross", "height"), (*HOME_XY, .10)):
        data.qpos[model.joint(name).qposadr[0]] = position
    mujoco.mj_forward(model, data)
    return data


def transfer_commands(dt, start_xy, target_xy, drop_xy, source_height, force, ball, initial_yaw, yaw,
                      max_accel=1.8, source_velocity=None):
    """Generate actuator setpoints using only the supplied pick and place estimates."""
    # The cubic transfer has peak acceleration 6 * distance / duration².
    # Limit it to 1.8 m/s² for spheres on long paths.
    transfer = .8
    if ball:
        transfer = max(transfer, math.sqrt(6 * np.linalg.norm(drop_xy - target_xy) / max_accel))
    for step in range(round((END + PREP + .16 + transfer - .8) / dt)):
        elapsed = step * dt - PREP
        t = elapsed
        if elapsed > 1.9:
            in_transfer = min(elapsed - 1.9, transfer)
            t = elapsed - in_transfer * (1 - .8 / transfer)
        phase, x, z, squeeze = command(max(t, 0), force)
        source = target_xy
        if source_velocity is not None:
            source = target_xy + source_velocity * min(step * dt, PREP + 1.15)
        if t < 0:
            phase = "Position"
            xy = start_xy + (source - start_xy) * smooth(t, -PREP, -.10)
        else:
            xy = source + (drop_xy - source) * (x / BIN_X)
        if phase == "Close":
            squeeze *= smooth(t, .5, .68)
        # Keep the release close to the tray floor to limit impact and rebound.
        z -= .022 * smooth(t, 2.7, 3.2) * (1 - smooth(t, 3.55, 3.95))
        z += source_height * (1 - smooth(t, 1.3, 1.9))
        controls = (xy[0], z, squeeze, squeeze, xy[1])
        if yaw is not None:
            controls += (initial_yaw + (yaw - initial_yaw) * smooth(elapsed, -PREP, -.12),)
            if elapsed < -.12 and abs(yaw - initial_yaw) > .03:
                phase = "Rotate"
        yield phase, t, controls


def grasp_steps(model, data, target, parts=PARTS, measured_mu=None, *, tray="tray", yaw=None, observe=None,
                drop_xy=None):
    """Advance physics to the next display sample; return the score on completion."""
    start_positions = {p.id: data.body(p.id).xpos.copy() for p in parts}
    target_xy = start_positions[target.id][:2]
    mu = target.mu if measured_mu is None else measured_mu
    force = min(MAX_FORCE, 1.8 * target.mass_g / 1000 * 9.81 / (2 * mu))
    start_xy = data.body("carriage").xpos[:2].copy()
    if drop_xy is None:
        drop_xy = data.body(tray).xpos[:2].copy()
    source_height = max(0., start_positions[target.id][2] - target.width_mm / 2000)
    initial_yaw = float(data.joint("yaw").qpos[0]) if yaw is not None else 0.
    hold, settled = [], []
    pads = {model.geom(name).id for name in ("left_pad", "right_pad")}
    geom_id = model.geom(target.id + "_geom").id
    wrench = np.zeros(6)
    peak_rise, neighbor_shift = 0., 0.
    dt = model.opt.timestep
    sample_interval = round(.04 / dt)
    commands = transfer_commands(dt, start_xy, target_xy, drop_xy, source_height, force,
                                 target.shape == "球", initial_yaw, yaw)
    for step, (phase, t, controls) in enumerate(commands):
        data.ctrl[:] = controls
        mujoco.mj_step(model, data)
        if observe is not None:
            observe(target)
        if step % sample_interval:
            continue
        mujoco.mj_forward(model, data)
        touching = set()
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            if geom_id not in (a, b):
                continue
            pad = a if b == geom_id else b
            if pad in pads:
                mujoco.mj_contactForce(model, data, i, wrench)
                if wrench[0] > .05:
                    touching.add(pad)
        rise = float(data.body(target.id).xpos[2] - start_positions[target.id][2])
        peak_rise = max(peak_rise, rise)
        for p in parts:
            if p.id != target.id:
                shift = np.linalg.norm(data.body(p.id).xpos[:2] - start_positions[p.id][:2])
                neighbor_shift = max(neighbor_shift, shift)
        if 1.68 <= t <= 1.88:
            hold.append(rise >= .08 and touching == pads)
        if t >= 3.9:
            settled.append(in_tray(model, data, target, tray) and not touching)
        yield phase, rise
    lifted = bool(hold) and all(hold)
    ok = bool(lifted and settled and all(settled) and neighbor_shift < .003)
    return dict(ok=ok, lifted=lifted, delivered=bool(lifted and settled and all(settled)), peak_mm=round(peak_rise * 1000, 1),
                neighbor_mm=round(neighbor_shift * 1000, 2), force_N=round(force, 2))


def focused_steps(part, steps):
    """Attach the currently visited object to each frame without losing the result."""
    while True:
        try:
            phase, rise = next(steps)
        except StopIteration as done:
            return done.value
        yield part, phase, rise


def camera_rgb(renderer, data):
    renderer.update_scene(data, camera="vision")
    # Matte illumination keeps the four pigments distinguishable in the RGB frame.
    for light in renderer.scene.lights[:renderer.scene.nlight]:
        light.specular[:] = 0
        light.diffuse[:] *= .65
    return renderer.render()


def camera_transfer(model, data, source, destination, degrees, ball, from_parking):
    """Run calibrated commands; keep all object state on the physics side."""
    dt = model.opt.timestep
    interval = round(.04 / dt)
    drop = np.array(destination)
    yaw = math.radians(degrees)

    def drive(phase, controls, step):
        data.ctrl[:] = controls
        mujoco.mj_step(model, data)
        if step % interval == 0:
            mujoco.mj_forward(model, data)
            yield phase

    for step in range(round(.85 / dt)):
        yield from drive("Inspect", (HOME_XY[0], .10, -.6, -.6, HOME_XY[1], 0), step)
    commands = transfer_commands(dt, HOME_XY, source, drop, .008 if from_parking else 0.,
                                 3.4, ball, 0., yaw, max_accel=.9)
    for step, (phase, _, controls) in enumerate(commands):
        yield from drive(phase, controls, step)
    # Clear the overhead view before using fresh pixels to verify a relocation.
    for step in range(round(1.1 / dt)):
        blend = smooth(step * dt, 0, .85)
        xy = drop + (HOME_XY - drop) * blend
        yield from drive("Reobserve", (xy[0], .115 - .015*blend, -.6, -.6, xy[1], yaw*(1-blend)), step)
    mujoco.mj_forward(model, data)


def task_steps(model, data, candidates, order, parts, readings):
    target = candidates[0]
    if order:
        for part in candidates:
            mu = yield from focused_steps(part, probe_steps(model, data, part))
            readings[part.id] = mu
            yield part, "ProbeResult", 0.
        target = select_measured(candidates, order, readings)
    result = yield from focused_steps(target, grasp_steps(model, data, target, parts, readings.get(target.id)))
    return target, result


def select_measured(candidates, order, readings):
    missing = [p.id for p in candidates if readings[p.id] is None or readings[p.id] <= 0]
    if missing:
        raise ValueError("双指滑动测量不足，无法可靠排序：" + "、".join(missing))
    resolution = .005
    eligible = [p for p in candidates if order.required_mu is None
                or abs(readings[p.id] - order.required_mu) <= resolution]
    if not eligible:
        raise ValueError("试测完成，没有物体符合指定的摩擦系数。")
    best = FRICTION_RANK[order.rank](readings[p.id] for p in eligible)
    tied = [p for p in eligible if abs(readings[p.id] - best) <= resolution]
    if len(tied) != 1:
        raise ValueError("实测值接近，无法区分，请指定编号：" + "、".join(p.id for p in tied))
    return tied[0]


def execute(target, record=False, *, candidates=None, order=None):
    model = scene()
    data = initial_state(model)
    readings = {}
    steps = task_steps(model, data, candidates or [target], order, PARTS, readings)
    frames = []
    while True:
        try:
            active, phase, _ = next(steps)
        except StopIteration as done:
            selected, result = done.value
            result["target_id"] = selected.id
            return model, frames, result
        if phase == "ProbeResult":
            mu = readings[active.id]
            print(f"{active.id} 指面滑动摩擦实测：" + (f"{mu:.3f}" if mu is not None else "样本不足"))
        if record:
            frames.append((data.time, phase, data.qpos.copy(), active, readings.get(active.id)))


def draw_station(renderer, model, data, target, font, parts=PARTS, *, center_labels=False):
    from PIL import Image, ImageDraw

    renderer.update_scene(data, camera="station")
    image = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(image)
    cam_id = model.camera("station").id
    w, h = image.size
    focal = h / (2 * math.tan(math.radians(model.cam_fovy[cam_id]) / 2))
    for p in parts:
        local = data.cam_xmat[cam_id].reshape(3, 3).T @ (data.body(p.id).xpos - data.cam_xpos[cam_id])
        u, v = w / 2 - focal * local[0] / local[2], h / 2 + focal * local[1] / local[2]
        ink = "#fff66b" if p == target else "#f3f5f5"
        if p == target:
            radius = focal * (p.width_mm / 2000 + .007) / -local[2]
            draw.ellipse((u-radius, v-radius, u+radius, v+radius), outline=ink, width=2)
        label_xy = (u, v) if center_labels else (u + 8, v - 20)
        draw.text(label_xy, p.id, anchor="mm" if center_labels else "la", fill=ink, font=font,
                  stroke_width=1, stroke_fill="#203235")
    return image


def save_gif(model, frames, target, result, path):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=16)
    data = mujoco.MjData(model)
    images = []
    w, h = 560, 320
    with mujoco.Renderer(model, h, w) as renderer:
        for now, phase, qpos, active, estimate in frames[::2]:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            image = Image.new("RGB", (w, h + 48), "#152c32")
            image.paste(draw_station(renderer, model, data, active, font), (0, 48))
            draw = ImageDraw.Draw(image)
            draw.text((12, 4), f"{active.id}   |   {phase}   |   {now:.1f} s", font=font)
            detail = f"{active.width_mm} mm    {active.mass_g} g"
            if estimate is not None:
                detail += f"    measured friction {estimate:.3f}"
            if not phase.startswith("Probe"):
                detail += f"    grip {result['force_N']:.2f} N/jaw"
            draw.text((12, 25), detail, font=font)
            images.append(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], loop=0,
                   duration=[80] * (len(images) - 1) + [1000], disposal=2)


def main():
    parser = argparse.ArgumentParser(description="本地千问 2B 多物体抓取，每次运行重置场景。")
    parser.add_argument("instruction", nargs="?", help="例如：抓最大的红球")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="打开实时抓取窗口，可预填一条指令")
    mode.add_argument("--vision", action="store_true", help="打开仅相机画面模式")
    mode.add_argument("--conveyor", action="store_true", help="打开视觉流水线连续分拣窗口")
    mode.add_argument("--crowded", action="store_true", help="打开拥挤料盘三策略对照窗口")
    mode.add_argument("--cli", action="store_true", help="在终端中交互")
    parser.add_argument("--list", action="store_true", help="查看场景物体")
    parser.add_argument("--resolve-only", action="store_true", help="只查看匹配结果")
    parser.add_argument("--gif", type=Path, help="保存带目标标记的仿真回放")
    args = parser.parse_args()
    if args.conveyor:
        if args.resolve_only or args.list or args.gif:
            parser.error("--conveyor 用于实时流水线分拣。")
        from conveyor_view import run
        run(args.instruction)
        return 0
    if args.crowded:
        if args.instruction or args.resolve_only or args.list or args.gif:
            parser.error("--crowded 是独立的三策略对照实验。")
        from crowded_view import run
        run()
        return 0
    if (args.gui or args.vision) and (args.resolve_only or args.list or args.gif):
        parser.error("--list、--resolve-only 和 --gif 适用于命令行模式。")
    use_window = (not any((args.cli, args.instruction is not None, args.list, args.resolve_only, args.gif))
                  and (sys.stdin is None or sys.stdin.isatty()))
    if args.gui or args.vision or use_window:
        from pick_gui import run_gui
        run_gui(args.instruction, vision=args.vision)
        return 0
    if args.list:
        for p in PARTS:
            print(p.describe())
        return 0
    text = (args.instruction if args.instruction is not None else input("请描述要抓的物体：")).strip()
    if not text:
        parser.error("指令为空。")
    try:
        candidates, order = resolve_request(text)
    except ValueError as exc:
        print(exc)
        return 2
    print("指令：", text)
    if not candidates:
        print("没有匹配的物体，夹爪停在原位。用 --list 查看场景。")
        return 2
    if order:
        print("待试测：" + "、".join(p.id for p in candidates))
        if args.resolve_only:
            return 0
    elif len(candidates) > 1:
        print("匹配到多个物体，请补充编号或大小：")
        for p in candidates:
            print(p.describe())
        if args.instruction is not None or args.resolve_only:
            return 2
        choice = input("输入上面的编号继续，直接回车取消：").strip().upper()
        candidates = [p for p in candidates if p.id == choice]
        if not candidates:
            print("已取消。")
            return 2
    target = candidates[0]
    if not order:
        print("目标：", target.describe())
    if args.resolve_only:
        return 0
    try:
        model, frames, result = execute(target, record=args.gif is not None, candidates=candidates, order=order)
    except ValueError as exc:
        print(exc)
        return 2
    if order:
        print("根据实测选中：", result["target_id"])
    print(f"每指 {result['force_N']} N，最大升高 {result['peak_mm']} mm，"
          f"其他物体最大平移 {result['neighbor_mm']} mm。")
    print("抓取并入盘成功。" if result["ok"] else "未达到抓取验收条件。")
    if args.gif:
        save_gif(model, frames, target, result, args.gif)
        print("回放：", args.gif.resolve())
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
