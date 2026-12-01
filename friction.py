"""Estimate finger/object sliding friction by physically probing each candidate."""

from statistics import median

import mujoco
import numpy as np

from demo import smooth


def sliding_ratio(model, data, object_geom, pads):
    """Estimate |Ft|/Fn only from bilateral contacts with measured surface slip."""
    normal = tangential = 0.
    sliding_pads = set()
    wrench = np.zeros(6)
    jacobian = np.empty((3, model.nv))
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        if object_geom not in (a, b):
            continue
        pad = b if a == object_geom else a
        if pad not in pads:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        if wrench[0] < .004:
            continue
        # Velocity of both surfaces at this same contact point includes ball rotation.
        mujoco.mj_jac(model, data, jacobian, None, contact.pos, model.geom_bodyid[pad])
        velocity = jacobian @ data.qvel
        mujoco.mj_jac(model, data, jacobian, None, contact.pos, model.geom_bodyid[object_geom])
        velocity -= jacobian @ data.qvel
        tangent_axes = contact.frame.reshape(3, 3)[1:]
        if np.linalg.norm(tangent_axes @ velocity) < .006:
            continue
        sliding_pads.add(pad)
        normal += wrench[0]
        tangential += np.linalg.norm(wrench[1:3])
    if sliding_pads == pads:
        return float(tangential / normal)
    return None


def probe_steps(model, data, part, *, yaw=None, observe=None):
    """Lightly pinch, slide the pads upward, release, then return to travel height."""
    start = data.body("carriage").xpos.copy()
    center = data.body(part.id).xpos.copy()
    source_height = max(0., center[2] - part.width_mm / 2000)
    initial_yaw = float(data.joint("yaw").qpos[0]) if yaw is not None else 0.
    object_geom = model.geom(part.id + "_geom").id
    pads = {model.geom(name).id for name in ("left_pad", "right_pad")}
    samples = []
    dt = model.opt.timestep
    for step in range(round(3.0 / dt)):
        t = step * dt
        xy = start[:2] + (center[:2] - start[:2]) * smooth(t, 0, .6)
        z = .10 * (1 - smooth(t, .6, 1.0))
        z += .012 * smooth(t, 1.7, 2.25) + .088 * smooth(t, 2.5, 2.97)
        if t < 1:
            phase, force = "ProbeApproach", -.6
        elif t < 1.7:
            phase, force = "ProbePinch", .15 * smooth(t, 1, 1.12)
        elif t < 2.25:
            phase, force = "ProbeSlide", .15
        else:
            phase, force = "ProbeRelease", -.6
        data.ctrl[:5] = xy[0], z + source_height, force, force, xy[1]
        if yaw is not None:
            data.ctrl[5] = initial_yaw + (yaw - initial_yaw) * smooth(t, 0, .55)
        mujoco.mj_step(model, data)
        if observe is not None:
            observe(part)
        if step % round(.008 / dt) == 0 and phase == "ProbeSlide":
            mujoco.mj_forward(model, data)
            ratio = sliding_ratio(model, data, object_geom, pads)
            if ratio is not None:
                samples.append(ratio)
        if step % round(.04 / dt) == 0:
            mujoco.mj_forward(model, data)
            yield phase, float(data.body(part.id).xpos[2] - center[2])
    mujoco.mj_forward(model, data)
    if len(samples) < 5:
        return None
    return median(samples)
