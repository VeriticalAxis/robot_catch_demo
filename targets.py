"""Local Qwen command parsing and deterministic matching against the scene."""

import json
import random
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, replace


MODEL = "qwen3.5:2b-q4_K_M"
COLORS = {"红": ".88 .12 .11", "蓝": ".10 .38 .92", "绿": ".12 .64 .34", "黄": ".96 .70 .08"}


@dataclass(frozen=True)
class Part:
    id: str
    color: str
    shape: str
    width_mm: int  # cube edge or sphere diameter
    mass_g: int
    mu: float       # sliding friction against the pads
    damping: float  # contact damping ratio; lower means a bouncier material here
    x: float
    y: float

    def describe(self):
        return (f"{self.id}  {self.color}色{self.shape}  {self.width_mm} mm"
                f"  {self.mass_g} g  指面摩擦系数 {self.mu:.2f}  接触阻尼比 {self.damping:.2f}")


PARTS = (
    Part("A1", "红", "球", 34, 45, .35, .64, -.22, .09),
    Part("A2", "红", "球", 52, 95, .56, .83, -.11, .09),
    Part("A3", "蓝", "方块", 38, 76, .42, .98, 0, .09),
    Part("A4", "绿", "球", 46, 72, .67, .56, .11, .09),
    Part("B1", "蓝", "球", 42, 65, .31, .75, -.22, -.08),
    Part("B2", "黄", "方块", 36, 57, .79, .92, -.11, -.08),
    Part("B3", "红", "方块", 48, 115, .48, .89, 0, -.08),
    Part("B4", "蓝", "方块", 44, 88, .60, .70, .11, -.08),
)


def shuffled_layout(parts, rng):
    # One object per cell; 5 mm jitter keeps fully open jaws clear of adjacent parts.
    slots = [(p.x, p.y) for p in PARTS]
    rng.shuffle(slots)
    return tuple(replace(p, x=x + rng.uniform(-.005, .005), y=y + rng.uniform(-.005, .005))
                 for p, (x, y) in zip(parts, slots))


def random_parts(rng: random.Random):
    shapes = ("球", "方块")
    kinds = [("蓝", "方块"), ("红", "球"), ("绿", rng.choice(shapes)), ("黄", rng.choice(shapes))]
    kinds.extend((rng.choice(tuple(COLORS)), rng.choice(shapes)) for _ in range(len(PARTS) - len(kinds)))
    rng.shuffle(kinds)
    widths = rng.sample(range(32, 54), len(PARTS))
    frictions = rng.sample(range(31, 81), len(PARTS))
    dampings = rng.sample(range(58, 99), len(PARTS))
    parts = [replace(p, color=color, shape=shape, width_mm=width, mass_g=rng.randint(45, 110),
                     mu=mu / 100, damping=damping / 100)
             for p, (color, shape), width, mu, damping in zip(PARTS, kinds, widths, frictions, dampings)]
    return shuffled_layout(parts, rng)


def dense_layout(parts, rng):
    """Place two close rows with a bend at a random end of each row."""
    shuffled = list(parts)
    rng.shuffle(shuffled)
    transpose = rng.choice((True, False))
    cx, cy = rng.uniform(-.008, .008), rng.uniform(-.012, .012)
    positions = {}

    def spacing(first, second):
        return (first.width_mm + second.width_mm) / 2000 + rng.uniform(.006, .011)

    for offset, side in ((0, -1), (4, 1)):
        end, middle, far, branch = shuffled[offset:offset + 4]
        sign = rng.choice((-1, 1))
        row = side * rng.uniform(.045, .051)
        corner = sign * spacing(end, middle)
        for part, x, y in ((middle, 0, row), (end, corner, row),
                           (far, -sign * spacing(far, middle), row),
                           (branch, corner, row + side * spacing(end, branch))):
            x += rng.uniform(-.0007, .0007)
            y += rng.uniform(-.0007, .0007)
            if transpose:
                x, y = y, x
            positions[part.id] = (cx + x, cy + y)
    return tuple(replace(p, x=positions[p.id][0], y=positions[p.id][1]) for p in parts)

RANK = {
    "最大": ("width_mm", max), "最小": ("width_mm", min),
    "最弹": ("damping", min), "最不弹": ("damping", max),
    "最左": ("x", min), "最右": ("x", max),
    "最重": ("mass_g", max), "最轻": ("mass_g", min),
}
FRICTION_RANK = {"最滑": min, "摩擦最大": max}


@dataclass(frozen=True)
class FrictionOrder:
    rank: str
    required_mu: float | None = None


ID_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]\d+(?![A-Za-z0-9])")
SIZE_TOKEN = re.compile(r"(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米)", re.I)
MU_TOKEN = re.compile(r"(?:指面)?摩擦系数\s*(?:等于|为|是|=)?\s*(\d+(?:\.\d+)?)")
DAMPING_TOKEN = re.compile(r"(?:接触)?阻尼比\s*(?:等于|为|是|=)?\s*(\d+(?:\.\d+)?)")
FIELDS = {
    "action": ["pick", "clarify"], "color": ["", *COLORS, "紫", "橙", "黑", "白", "粉", "灰", "棕"],
    "shape": ["", "球", "方块"], "rank": ["", *RANK, *FRICTION_RANK],
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(FIELDS),
          "properties": {k: {"type": "string", "enum": v} for k, v in FIELDS.items()}}
PROMPT = """你是单物体抓取指令的属性提取器。只提取用户明确说的属性，缺省填空字符串。
单目标抓取、挑选或物体描述用 pick。否定、选择多个、多个排序条件、非抓取任务、不支持的描述或条件用 clarify。
color 是单字颜色。方形积木/立方体=方块，圆球/球体=球。大一点/最大的=最大。最光滑/摩擦最小=最滑。
弹性最大/反弹最高=最弹，弹性最小=最不弹。编号和毫米尺寸由程序另行提取。
例：抓红球 → {"action":"pick","color":"红","shape":"球","rank":""}
例：拿最有弹性的蓝色方块 → {"action":"pick","color":"蓝","shape":"方块","rank":"最弹"}
例：抓最左边的物体 → {"action":"pick","color":"","shape":"","rank":"最左"}
同一条件可能对应多个物体，由外部程序负责消歧，无需因为没指定颜色或形状而输出 clarify。
可用字段和取值：""" + json.dumps(FIELDS, ensure_ascii=False)


def parse_instruction(text):
    if re.search(r"大于|小于|超过|不少于|不超过|以上|以下|之间|至少|至多|[<>≤≥]|不是|不要|别抓|除了|以外|所有|分别|各一个|[两二三四五六七八九十][个件颗]", text):
        raise ValueError("请给出一个目标。尺寸支持精确值，比较支持单个最高或最低条件。")
    if re.search(r"恢复系数|弹性系数|弹性模量|刚度", text):
        raise ValueError("本场景的弹性参数为接触阻尼比，可指定阻尼比或选择“最有弹性的”。")
    words = re.sub(r"(?:直径|边长|尺寸)?\s*" + SIZE_TOKEN.pattern, "", text, flags=re.I)
    for token in (ID_TOKEN, MU_TOKEN, DAMPING_TOKEN):
        words = token.sub("", words)
    if re.search(r"[0-9]", words):
        raise ValueError("无法识别这个数值条件。可指定编号、毫米或厘米尺寸、摩擦系数或阻尼比。")
    if words != text and re.fullmatch(
            r"(?:\s|请|把|帮我|给我|抓取?|抓起|拿|选择|编号|为|是|的|那个|物体|物品|目标|放入盘中|[。，！])*", words):
        return {"action": "pick", "shape": "", "rank": "", "color": ""}
    payload = {"model": MODEL, "messages": [{"role": "system", "content": PROMPT},
               {"role": "user", "content": words}], "format": SCHEMA, "stream": False,
               "think": False, "keep_alive": "5m",
               "options": {"num_ctx": 2048, "num_predict": 96, "temperature": 0, "seed": 42}}
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        # Keep local requests independent of any system HTTP proxy.
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with client.open(request, timeout=90) as response:
            reply = json.load(response)
        fields = json.loads(reply["message"]["content"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"本机 Ollama 未返回有效解析。请确认 ollama serve 正在运行，"
                         f"且 ollama list 中有 {MODEL}。详情：{exc}") from exc
    if not isinstance(fields, dict) or set(fields) != set(FIELDS) or any(
            fields[k] not in choices for k, choices in FIELDS.items()):
        raise ValueError("模型输出的属性格式有误，请换一种说法。")
    if fields["action"] != "pick":
        raise ValueError("请描述一个要抓的目标，例如“抓最大的红球”。")
    # Reject explicit conditions if the language model overlooked them.
    for literal in FIELDS["color"][1:]:
        if literal in text and fields["color"] != literal:
            raise ValueError("颜色条件不明确，请只指定一种颜色。")
    for pattern, value in [(r"球", "球"), (r"方块|立方体|方形", "方块")]:
        if re.search(pattern, text) and fields["shape"] != value:
            raise ValueError("形状条件不明确，请只指定一种形状。")
    return fields


def match_parts(text, fields, parts=PARTS):
    ids = {s.upper() for s in ID_TOKEN.findall(text)}
    sizes = {float(n) * (10 if unit in ("cm", "厘米") else 1)
             for n, unit in SIZE_TOKEN.findall(text.lower())}
    frictions = {float(n) for n in MU_TOKEN.findall(text)}
    dampings = {float(n) for n in DAMPING_TOKEN.findall(text)}
    if any(len(values) > 1 for values in (ids, sizes, frictions, dampings)):
        raise ValueError("同一属性存在多个值，请描述一个物体。")
    candidates = [p for p in parts if (not ids or p.id in ids) and (not sizes or p.width_mm in sizes)
                  and (not fields["color"] or p.color == fields["color"])
                  and (not fields["shape"] or p.shape == fields["shape"])
                  and (fields["rank"] in FRICTION_RANK or not frictions or p.mu in frictions)
                  and (not dampings or p.damping in dampings)]
    if fields["rank"] in RANK and candidates:
        attr, extreme = RANK[fields["rank"]]
        value = extreme(getattr(p, attr) for p in candidates)
        candidates = [p for p in candidates if getattr(p, attr) == value]
    return candidates


def resolve_request(text, parts=PARTS):
    fields = parse_instruction(text)
    candidates = match_parts(text, fields, parts)
    order = None
    if fields["rank"] in FRICTION_RANK:
        exact = MU_TOKEN.search(text)
        order = FrictionOrder(fields["rank"], float(exact[1]) if exact else None)
    return candidates, order
