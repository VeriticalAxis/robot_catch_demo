"""Moving-belt physics, RGB tracking and continuous sample sorting."""

from dataclasses import dataclass, replace
import math
from random import Random
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from demo import smooth
from pick import CAMERA_HEIGHT_M, HOME_XY, camera_rgb, initial_state, scene, transfer_commands
from targets import COLORS, Part
from vision import Detection, detect


BELT_Y, BELT_Z, SPEED = .080, .018, .013
PITCH, SPACING = .056, .102
INLET, EXIT = -.423, .348
PICK_MIN, PICK_MAX = -.215, .222
SHELF_Y = -.103
SLOTS = tuple((x, SHELF_Y) for x in (-.165, -.055, .055, .165))
IDLE = (HOME_XY[0], .105, -.6, -.6, HOME_XY[1], 0.)


def build_fixture(world):
    world.remove(world.find("body[@name='parking']"))
    tray = world.find("body[@name='tray']")
    tray.set("pos", f"0 {SHELF_Y} 0")
    for geom in tray.findall("geom"):
        for key in ("pos", "size"):
            xyz = np.fromstring(geom.get(key), sep=" ")
            xyz[0] *= 3.55
            if geom.get("name") != "tray_floor":
                xyz[2] = .0045
            geom.set(key, " ".join(map(str, xyz)))
    belt = ET.SubElement(world, "body", name="conveyor", pos=f"0 {BELT_Y} 0")
    ET.SubElement(belt, "joint", name="belt_slide", type="slide", axis="1 0 0")
    ET.SubElement(belt, "geom", name="belt_surface", type="box", size=".56 .055 .009",
                  pos="0 0 .009", mass="12", rgba=".16 .19 .20 1", friction="1 .01 .001")
    # Periodic tread markings travel with the physical surface.
    for i in range(-10, 11):
        ET.SubElement(belt, "geom", type="box", size=".001 .054 .00015", pos=f"{i*PITCH} 0 .018",
                      rgba=".26 .30 .31 1", contype="0", conaffinity="0", mass="0")
    for sign in (-1, 1):
        ET.SubElement(world, "geom", type="box", size=".5 .003 .009", pos=f"0 {BELT_Y+sign*.059} .009",
                      rgba=".48 .53 .53 1")


@dataclass(frozen=True)
class Rule:
    color: str
    shape: str
    op: str = ""
    size: float = 0.

    def accepts(self, p):
        if (self.color and self.color != p.color) or (self.shape and self.shape != p.shape):
            return False
        w = round(p.width_mm)
        if self.op == ">":
            return w > self.size
        if self.op == "<":
            return w < self.size
        if self.op == ">=":
            return w >= self.size
        if self.op == "<=":
            return w <= self.size
        return self.op != "=" or w == self.size

    def describe(self):
        kind = (self.color + "色" if self.color else "") + (self.shape or "物体")
        return kind + (f" · 尺寸 {self.op} {self.size:g} mm" if self.op else "")


def parse_rule(text):
    words = re.sub(r"[\s，。！、]", "", text.lower())
    for prefix in ("请", "帮我", "把", "将", "传送带上", "流水线上", "持续", "连续", "抓取",
                   "分拣", "挑出", "抓", "拿", "所有", "全部", "都"):
        words = words.replace(prefix, "")
    words = words.removesuffix("来")
    for suffix in ("放到台子上", "放到收料台上", "放到台上", "到台子上", "到收料台", "到台上", "出来"):
        words = words.removesuffix(suffix)
    words = words.replace("的", "").replace("色", "")
    if not words and re.fullmatch(r"\s*(?:全部|所有)\s*", text):
        return Rule("", "")
    if not words:
        raise ValueError("请输入筛选条件，例如蓝色方块。")
    colors = [c for c in COLORS if c in words]
    if len(colors) > 1:
        raise ValueError("每条规则可指定一种颜色。")
    color = next(iter(colors), "")
    if color:
        words = words.replace(color, "")
    words = words.replace("立方体", "方块").replace("积木", "方块").replace("球体", "球").replace("圆球", "球")
    shapes = [s for s in ("方块", "球") if s in words]
    if len(shapes) > 1:
        raise ValueError("每条规则可指定一种形状。")
    shape = next(iter(shapes), "")
    if shape:
        words = words.replace(shape, "")
    explicit_all = words in ("物体", "样品", "物品")
    words = re.sub(r"物体|样品|物品|尺寸|直径|边长", "", words)
    if not words and (shape or color or explicit_all):
        return Rule(color, shape)
    ops = {"大于": ">", "超过": ">", "小于": "<", "小于等于": "<=", "不超过": "<=", "至多": "<=", "至少": ">=",
           "不小于": ">=", "大于等于": ">=", "不低于": ">=", "等于": "=", "为": "=", "≤": "<=", "≥": ">="}
    match = re.fullmatch(r"([^\d]*)(\d+(?:\.\d+)?)(毫米|mm|厘米|cm)(以上|以下)?", words)
    if match:
        op, number, unit, suffix = match.groups()
        if (not op or op in ops or op in (">", "<", ">=", "<=", "=")) and not (op and suffix):
            comparison = ops.get(op, op) or {"以上": ">=", "以下": "<="}.get(suffix, "=")
            return Rule(color, shape, comparison, float(number) * (10 if unit in ("厘米", "cm") else 1))
    raise ValueError("支持颜色、球或方块和尺寸条件，例如“大于 40 毫米的红球”。")


class BeltPlant:
    """Feed and exchange boundaries belong to the plant, outside the RGB sorting policy."""

    def __init__(self, seed=None):
        self.rng = Random(seed)
        kinds = [(color, shape) for color in COLORS for shape in ("球", "方块")]
        self.parts = [Part(f"C{i+1}", color, shape, size,
                           self.rng.randint(55, 95), .55, .85, 0., BELT_Y)
                      for i, (color, shape, size) in enumerate(
                          (c, s, size) for size in (33, 40, 48) for c, s in kinds)]
        self.model = scene(self.parts, wrist=True, fixture=build_fixture)
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = 880, 440
        self.data = initial_state(self.model)
        self.dt = self.model.opt.timestep
        self.q = [self.model.body(p.id).jntadr[0] for p in self.parts]
        self.ids = [self.model.body(p.id).id for p in self.parts]
        self.active = set()
        self.deck = []
        self.next_feed = self.steps = 0
        for i in range(len(self.parts)):
            self.recycle(i)
        starters = [("绿","球"), ("蓝","方块"), ("红","球"), ("黄","方块"),
                    ("蓝","方块"), ("红","方块"), ("蓝","球")]
        for n, kind in enumerate(starters):
            pool = [i for i,p in enumerate(self.parts) if (p.color,p.shape)==kind and i not in self.active]
            self.feed(self.rng.choice(pool), INLET + n * SPACING)
        self.next_feed = SPACING / SPEED
        mujoco.mj_forward(self.model, self.data)

    def place(self, i, x, y, z, vx):
        joint = self.q[i]
        pos, vel = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
        self.data.qpos[pos:pos+7] = (x, y, z, 1, 0, 0, 0)
        self.data.qvel[vel:vel+6] = (vx, 0, 0, 0, 0, 0)
        self.data.qacc_warmstart[vel:vel+6] = 0.

    def recycle(self, i):
        self.active.discard(i)
        self.place(i, .9 + .075*(i % 8), .36 + .09*(i // 8), self.parts[i].width_mm/2000, 0.)

    def feed(self, i, x, color=None):
        if color is not None:
            self.parts[i] = replace(self.parts[i], color=color)
            self.model.geom(self.parts[i].id+"_geom").rgba[:3] = np.fromstring(COLORS[color], sep=" ")
        self.place(i, x, BELT_Y + self.rng.uniform(-.009,.009), BELT_Z + self.parts[i].width_mm/2000, SPEED)
        self.active.add(i)

    def service(self):
        for i in tuple(self.active):
            x,y,_ = self.data.xpos[self.ids[i]]
            if x > .446 or abs(y) > .30 or x < -.50:
                self.recycle(i)
        if self.data.time >= self.next_feed:
            if not self.deck:
                self.deck = [(c,s) for c in COLORS for s in ("球","方块")] + [("蓝","方块"),("红","球")]
                self.rng.shuffle(self.deck)
            color, shape = self.deck[-1]
            spare = [i for i,p in enumerate(self.parts) if i not in self.active and p.shape == shape]
            if spare:
                self.feed(self.rng.choice(spare), INLET, color)
                self.deck.pop()
            self.next_feed += SPACING / SPEED

    def exchange(self):
        for i in tuple(self.active):
            x,y,_ = self.data.xpos[self.ids[i]]
            if abs(x) < .235 and abs(y - SHELF_Y) < .056:
                self.recycle(i)
        mujoco.mj_forward(self.model, self.data)

    def step(self, controls):
        belt = self.data.joint("belt_slide")
        if belt.qpos[0] >= PITCH:
            belt.qpos[0] -= PITCH
        belt.qvel[0] = SPEED
        self.data.ctrl[:] = controls
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.steps % 25 == 0:
            self.service()


def observe_strip(rgb, ymin, ymax):
    h,w = rgb.shape[:2]
    top = max(0, round(h/2-ymax*h/CAMERA_HEIGHT_M))
    bottom = min(h, round(h/2-ymin*h/CAMERA_HEIGHT_M))
    return detect(rgb[top:bottom], full_shape=(h,w), offset=(0,top), skip_uncertain=True)


@dataclass
class Track:
    sample: Detection
    time: float
    speed: float = SPEED
    hits: int = 1
    attempted: bool = False

    def x_at(self, now):
        return self.sample.x + (now-self.time)*self.speed


class Sorter:
    def __init__(self, plant, capture, rule):
        self.plant, self.capture, self.rule = plant, capture, rule
        self.tracks = {}
        self.number = self.picked = self.passed = self.missed = self.batches = 0
        self.slots = []
        self.target = self.motion = None
        self.phase = "等待来料"
        self.next_scan = self.exchange_at = 0.
        self.last_event = ""

    def scan(self, rgb, now):
        detections = observe_strip(rgb, BELT_Y-.055, BELT_Y+.055)
        unmatched = set(self.tracks)
        for p in detections:
            if abs(p.x) > .398 or abs(p.y-BELT_Y) > .021:
                continue
            choices = [k for k in unmatched if (t:=self.tracks[k]).sample.color == p.color
                       and t.sample.shape == p.shape and abs(t.sample.width_mm-p.width_mm)<2.5
                       and abs(t.x_at(now)-p.x)<.030 and abs(t.sample.y-p.y)<.012]
            if choices:
                k = min(choices,key=lambda k:abs(self.tracks[k].x_at(now)-p.x))
                unmatched.remove(k)
                t = self.tracks[k]
                elapsed = now-t.time
                if elapsed > .08:
                    measured = (p.x-t.sample.x)/elapsed
                    t.speed = .6*t.speed + .4*float(np.clip(measured,.4*SPEED,1.6*SPEED))
                t.sample, t.time, t.hits = replace(p,id=k), now, t.hits+1
            elif p.x < (-.30 if now > .8 else EXIT):
                self.number += 1
                k = f"L{self.number}"
                self.tracks[k] = Track(replace(p,id=k),now)
        for k,t in list(self.tracks.items()):
            if t is self.target:
                continue
            if t.x_at(now) >= EXIT:
                if t.hits >= 2:
                    if self.rule.accepts(t.sample):
                        self.missed += 1
                    else:
                        self.passed += 1
                del self.tracks[k]
        if self.motion or self.exchange_at:
            return
        ready = [t for t in self.tracks.values() if not t.attempted and t.hits >= 2 and t.time == now
                 and PICK_MIN <= t.sample.x <= PICK_MAX and self.rule.accepts(t.sample)]
        if ready:
            self.target = max(ready,key=lambda t:t.sample.x)
            self.target.attempted = True
            self.motion = self.carry(self.target, SLOTS[len(self.slots)])

    def carry(self, track, slot):
        dt = self.plant.dt
        drop = np.array(slot)
        commands = transfer_commands(dt, HOME_XY, track.sample.xy, drop, BELT_Z, 3.4, track.sample.shape=="球",
                                     0., math.pi/2, max_accel=.9, source_velocity=np.array([track.speed,0.]))
        names = {"Position":"跟随来料","Rotate":"跟随来料","Approach":"随带下降","Close":"夹紧",
                 "Lift":"抬起","Transfer":"移向收料台","Lower":"下降","Release":"释放","Retract":"撤回"}
        for phase, _, controls in commands:
            self.phase = names[phase]
            yield controls
        for step in range(round(1.15/dt)):
            blend = smooth(step*dt,0,.9)
            x,y = drop + (HOME_XY-drop)*blend
            self.phase = "复核收料台"
            yield x,.115-.01*blend,-.6,-.6,y,(1-blend)*math.pi/2

    def verify(self):
        p = self.target.sample
        slot = SLOTS[len(self.slots)]
        seen = observe_strip(self.capture(), SHELF_Y-.057, SHELF_Y+.057)
        at_slot = [q for q in seen if np.linalg.norm(q.xy-slot)<.031]
        if (len(at_slot)==1 and at_slot[0].color==p.color and at_slot[0].shape==p.shape
                and abs(at_slot[0].width_mm-p.width_mm)<2.5):
            self.slots.append(slot)
            self.picked += 1
            self.last_event = f"{p.id} {p.color}色{p.shape} 已在收料台确认"
            if len(self.slots) == len(SLOTS):
                self.exchange_at = self.plant.data.time + 1.5
        else:
            self.missed += 1
            self.last_event = f"{p.id} 未确认入盘，记为漏抓"
            # Reopen the unverified destination only after exchanging the tray.
            self.exchange_at = self.plant.data.time + 1.5
        self.tracks.pop(p.id, None)
        self.motion = self.target = None
        self.phase = "等待来料"

    def advance(self, seconds):
        plant = self.plant
        for _ in range(round(seconds/plant.dt)):
            now = plant.data.time
            if self.exchange_at and now >= self.exchange_at:
                plant.exchange()
                self.slots.clear()
                self.batches += 1
                self.exchange_at = 0.
            if now >= self.next_scan:
                mujoco.mj_forward(plant.model,plant.data)
                self.scan(self.capture(),now)
                self.next_scan = now+.30
            controls = IDLE
            if self.motion is not None:
                try:
                    controls = next(self.motion)
                except StopIteration:
                    mujoco.mj_forward(plant.model,plant.data)
                    self.verify()
            if self.exchange_at:
                self.phase = "自动换盘"
            plant.step(controls)
        mujoco.mj_forward(plant.model,plant.data)
