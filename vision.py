"""RGB observations and pick decisions for the calibrated overhead workstation."""

from dataclasses import dataclass, replace
import math
import re

import numpy as np
from PIL import Image, ImageDraw

from crowded import AXES, clearance_move
from pick import CAMERA_HEIGHT_M, GOAL_SLOTS, PARK_SLOTS
from targets import SIZE_TOKEN, match_parts, parse_instruction


@dataclass(frozen=True)
class Detection:
    id: str
    color: str
    shape: str
    width_mm: float
    x: float
    y: float
    half_x: float
    half_y: float

    @property
    def xy(self):
        return np.array((self.x, self.y))

    def describe(self):
        return f"{self.id}  {self.color}色{self.shape}  约 {self.width_mm:.0f} mm"


def components(mask):
    """Flood each connected patch on a binary copy of a single color channel."""
    layer = Image.fromarray(mask.astype(np.uint8))
    while True:
        region = layer.getbbox()
        if region is None:
            return
        values = np.asarray(layer)
        y = region[1]
        x = int(np.flatnonzero(values[y])[0])
        ImageDraw.floodfill(layer, (x, y), 2)
        ys, xs = np.nonzero(np.asarray(layer) == 2)
        layer.paste(0, mask=layer.point([0, 0, 255] + [0] * 253))
        yield xs, ys


def detect(rgb, *, full_shape=None, offset=(0, 0), skip_uncertain=False):
    height, width = rgb.shape[:2] if full_shape is None else full_shape
    scale = CAMERA_HEIGHT_M / height
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    masks = {"红": (r > 2 * g) & (r > 2 * b) & (r > 36),
             "黄": (g > 2 * b) & (r > .95 * g) & (r < 1.8 * g) & (g > 36),
             "绿": (g > 1.52 * b) & (g > 2 * r) & (g > 36),
             "蓝": (b > 1.68 * g) & (b > 2 * r) & (b > 36)}
    objects = []
    for color, mask in masks.items():
        for xs, ys in components(mask):
            area = len(xs) * scale ** 2
            if area < .000035:  # sub-object antialiasing speckles
                continue
            u, v = xs.mean(), ys.mean()
            centered = (xs - u) + 1j * (ys - v)
            # Equal-area disk/square fits. The fourth moment gives a square's
            # orientation even when its two principal moments are equal.
            angle = np.angle(-(centered ** 4).mean()) / 4
            aligned = centered * np.exp(-1j * angle)
            side = math.sqrt(len(xs))
            radius = side / math.sqrt(math.pi)
            disk = np.mean(np.abs(centered) <= radius + .35)
            square = np.mean(np.maximum(np.abs(aligned.real), np.abs(aligned.imag)) <= side / 2 + .35)
            if (max(disk, square) < .978 or abs(disk - square) < .033
                    or not .022 <= side * scale <= .061):
                if skip_uncertain:
                    continue
                raise ValueError(f"{color}色轮廓有粘连、遮挡或形状不明确，已停手。")
            shape = "球" if disk > square else "方块"
            diameter = 2 * radius if shape == "球" else side
            objects.append(Detection("", color, shape, diameter * scale * 1000,
                                     (u + offset[0] - (width - 1) / 2) * scale,
                                     ((height - 1) / 2 - v - offset[1]) * scale,
                                     (np.ptp(xs) + 1) * scale / 2, (np.ptp(ys) + 1) * scale / 2))
    return objects


def resolve_visual(text, objects):
    return match_visual(text, parse_instruction(text), objects), None


def match_visual(text, fields, objects):
    if (fields["rank"] not in ("", "最小", "最大", "最左", "最右")
            or re.search(r"摩擦|阻尼|弹性|重量|质量|最滑|最重|最轻", text)):
        raise ValueError("单张彩色图像可以比较颜色、形状、大小和位置。材料属性请切换到带试测的随机密排模式。")
    rank = fields["rank"]
    # Allow one pixel of measurement uncertainty for dimensions and rankings.
    sizes = {float(n) * (10 if unit in ("cm", "厘米") else 1)
             for n, unit in SIZE_TOKEN.findall(text.lower())}
    if len(sizes) > 1:
        raise ValueError("请指定一个尺寸。")
    candidates = match_parts(SIZE_TOKEN.sub("", text), dict(fields, rank=""), objects)
    if sizes:
        desired = sizes.pop()
        candidates = [p for p in candidates if abs(p.width_mm - desired) <= 1.]
    if rank and candidates:
        size_rank = rank in ("最大", "最小")
        value = (lambda p: p.width_mm) if size_rank else (lambda p: 1000 * p.x)
        extreme = max if rank in ("最大", "最右") else min
        best = extreme(map(value, candidates))
        candidates = [p for p in candidates if abs(value(p) - best) <= 1.]
    return candidates


def jaw_boxes(part, angle, swept):
    axis = angle // 90
    half = (part.half_x, part.half_y)[axis]
    for sign in (-1, 1):
        lo, hi = part.xy - .021, part.xy + .021
        outer = .053 if swept else half + .010
        a, b = sorted((sign * half, sign * outer))
        lo[axis], hi[axis] = part.xy[axis] + a, part.xy[axis] + b
        yield lo, hi


def directions(part, objects):
    blocked = {angle: [] for angle in AXES}
    for angle in AXES:
        for other in objects:
            if other.id == part.id:
                continue
            for lo, hi in jaw_boxes(part, angle, True):
                distance = np.maximum(np.maximum(lo - other.xy, other.xy - hi) - .003, 0)
                if other.shape == "球":
                    hit = np.linalg.norm(distance) <= other.width_mm / 2000
                else:
                    hit = np.all(distance <= (other.half_x, other.half_y))
                if hit:
                    blocked[angle].append(other.id)
                    break
    return blocked


def free_slots(slots, objects):
    return [slot for slot in slots if all(np.max(np.abs(p.xy - slot)) > .077 for p in objects)]


def in_goal(p):
    return abs(p.x - .25) + p.half_x <= .101 and abs(p.y) + p.half_y <= .176


@dataclass(frozen=True)
class PlanFrame:
    active: Detection
    angle: int
    drop: tuple
    parking: bool
    phase: str


class VisionSession:
    """The controller receives RGB frames and sends Cartesian actuator requests."""

    def __init__(self, capture, transfer):
        self.capture = capture
        self.transfer = transfer
        self.objects = []
        self.fault = ""
        self.visible = False

    def scan(self, moved=None, drop=None):
        self.visible = False
        if self.fault:
            raise ValueError(self.fault)
        seen = detect(self.capture())
        if not self.objects:
            self.objects = [replace(p, id=f"V{i}") for i, p in
                            enumerate(sorted(seen, key=lambda p: (-p.y, p.x)), 1)]
            self.visible = True
            return
        unmatched = list(seen)
        tracked = []
        for old in self.objects:
            expected = drop if old.id == moved else old.xy
            # A released ball may settle off-center within its separated slot.
            tolerance = .025 if old.id == moved else .0035
            matches = [p for p in unmatched if p.color == old.color and p.shape == old.shape
                       and abs(p.width_mm - old.width_mm) <= 2
                       and np.linalg.norm(p.xy - expected) <= tolerance]
            if len(matches) != 1:
                raise ValueError(f"画面未能在预期位置唯一确认 {old.id}，已停手。")
            if old.id == moved:
                observed = matches[0]
                extent = np.abs(observed.xy - drop) + (observed.half_x, observed.half_y)
                if np.any(extent > (.051, .044)) or (drop[0] > 0 and not in_goal(observed)):
                    raise ValueError(f"{old.id} 的轮廓没有完整落入指定盘位，已停手。")
            tracked.append(replace(matches[0], id=old.id))
            unmatched.remove(matches[0])
        if unmatched:
            raise ValueError("画面多出了未确认的轮廓，已停手。")
        self.objects = tracked
        self.visible = True

    def task(self, selected):
        parked = []
        while True:
            goal = next(p for p in self.objects if p.id == selected.id)
            options = directions(goal, self.objects)
            angle = next((a for a in AXES if not options[a]), None)
            parking = angle is None
            slots = free_slots(PARK_SLOTS if parking else GOAL_SLOTS, self.objects)
            if not slots:
                raise ValueError("画面中没有足够空位，已停手。")
            if parking:
                movable = {p for p in self.objects if -.16 < p.x < .15 and p != goal}
                choice = clearance_move(goal, self.objects, movable, len(slots), directions)
                if choice is None:
                    raise ValueError("两面受阻，画面中找不到可行的移障顺序。")
                active, angle, _ = choice
            else:
                active = goal
            frame = PlanFrame(active, angle, slots[0], parking, "Inspect")
            for phase in self.transfer(active.xy, slots[0], angle, active.shape == "球", active.x < -.16):
                yield replace(frame, phase=phase)
            try:
                self.scan(active.id, slots[0])
            except ValueError as exc:
                self.fault = str(exc) + " 请重置或换桌后重新观察。"
                raise ValueError(self.fault) from exc
            if parking:
                parked.append(active.id)
            else:
                placed = next(p for p in self.objects if p.id == selected.id)
                return placed, {"ok": in_goal(placed), "moved": "、".join(parked)}


def overlay(rgb, objects, plan, font):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    w, h = image.size

    def pixel(xy):
        return ((w - 1) / 2 + xy[0] * h / CAMERA_HEIGHT_M, (h - 1) / 2 - xy[1] * h / CAMERA_HEIGHT_M)

    if plan is None or plan.phase == "Inspect":
        for p in objects:
            u, v = pixel(p.xy)
            draw.text((u, v), p.id, fill="white", font=font, anchor="mm", stroke_width=1, stroke_fill="#26303a")
    if plan:
        p = plan.active
        u, v = pixel(p.xy)
        r = max(p.half_x, p.half_y) * h / CAMERA_HEIGHT_M + 4
        draw.ellipse((u-r, v-r, u+r, v+r), outline="#fff078", width=2)
        for lo, hi in jaw_boxes(p, plan.angle, False):
            left, bottom = pixel(lo)
            right, top = pixel(hi)
            draw.rectangle((left, top, right, bottom), outline="#5cff94", width=2)
        u, v = pixel(plan.drop)
        draw.line((u-7, v, u+7, v), fill="white", width=2)
        draw.line((u, v-7, u, v+7), fill="white", width=2)
    return image
