"""Render the recorded MuJoCo joint states side by side, without a viewer."""

from pathlib import Path

import mujoco
from PIL import Image, ImageDraw, ImageFont


def save_replay(model, pair, path):
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    chinese = font_path.exists()
    def label(cn, en):
        return cn if chinese else en

    def font(size):
        if chinese:
            return ImageFont.truetype(str(font_path), size)
        return ImageFont.load_default(size=size)

    title, body, small = font(28), font(19), font(15)
    dark, muted = "#183038", "#455d62"
    colors = ["#b34726", "#00736c"]
    width, half, view_height = 920, 448, 226
    background = "#f3f3ee"
    phases = {"Approach": "接近", "Close": "闭合", "Lift": "提升", "Transfer": "平移",
              "Lower": "下降", "Release": "释放", "Retract": "撤回"}
    names = [label("固定夹持力", "Fixed force"), label("按负载调整夹持力", "Load-based force")]
    row = pair[0][0]
    states = [mujoco.MjData(model), mujoco.MjData(model)]
    output = []
    samples = list(range(0, len(pair[0][1]), 2))
    if samples[-1] != len(pair[0][1]) - 1:
        samples.append(len(pair[0][1]) - 1)
    with mujoco.Renderer(model, view_height, half) as renderer:
        for index in samples:
            t = pair[0][1][index].time
            image = Image.new("RGB", (width, 496), background)
            draw = ImageDraw.Draw(image)
            draw.text((10, 6), label("双指夹爪搬运实验", "Parallel gripper transfer"), font=title, fill=dark)
            info = (label("样本", "Trial") + f" {row['trial']:02d}    "
                    + label("质量", "Mass") + f" {row['mass_kg'] * 1000:.1f} g    "
                    + label("摩擦系数", "Friction") + f" {row['friction']:.3f}")
            draw.text((14, 48), info, font=small, fill=muted)
            phase = pair[0][1][index].phase
            draw.text((width - 14, 48), f"{t:.2f} s   /   {label(phases[phase], phase)}",
                      anchor="ra", font=small, fill=dark)
            for col, (trial, frames) in enumerate(pair):
                frame = frames[index]
                data = states[col]
                data.qpos[:] = frame.qpos
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="station")
                left = 8 + col * (half + 8)
                image.paste(Image.fromarray(renderer.render()), (left, 108))
                draw.rectangle((left, 79, left + 4, 101), fill=colors[col])
                draw.text((left + 12, 76), names[col], font=body, fill=dark)
                draw.text((left + half - 5, 80), f"{trial['force_per_jaw_N']:.2f} N"
                          + label(" / 指", " / jaw"), anchor="ra", font=small, fill=muted)
                metric = (label("上升", "Rise") + f" {frame.height * 1000:5.1f} mm     "
                          + label("两指法向力", "Contact L / R") +
                          f" {frame.normal[0]:.2f} / {frame.normal[1]:.2f} N")
                draw.text((left + 4, 341), metric, font=small, fill=dark)
            draw.text((12, 377), label("方块上升高度", "Block rise") + " (mm)", font=small, fill=dark)
            x0, x1, y0, chart_h = 62, width - 20, 465, 65
            duration = pair[0][1][-1].time
            for mark in (0, 80, 120):
                y = y0 - chart_h * mark / 130
                draw.line((x0, y, x1, y), fill="#c6ceca")
                draw.text((x0 - 8, y), str(mark), font=small, fill=muted, anchor="rm")
            for col, (_, frames) in enumerate(pair):
                points = [(x0 + (x1 - x0) * f.time / duration,
                           y0 - chart_h * f.height * 1000 / 130) for f in frames[:index + 1]]
                if len(points) >= 2:
                    draw.line(points, fill=colors[col], width=3)
            draw.text((x0, 469), "0 s", font=small, fill=muted)
            draw.text((x1, 469), f"{duration:.1f} s", font=small, anchor="ra", fill=muted)
            output.append(image)
    delays = [round(1000 * (pair[0][1][b].time - pair[0][1][a].time))
              for a, b in zip(samples, samples[1:])]
    output[0].save(path, save_all=True, append_images=output[1:], duration=delays + [1100],
                   loop=0, optimize=False, disposal=2)
