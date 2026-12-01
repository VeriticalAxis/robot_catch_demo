"""Real-time desktop controls for the MuJoCo picking station."""

from dataclasses import replace
from functools import partial
from queue import Empty, Queue
from pathlib import Path
from random import Random
import subprocess
import sys
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk

import mujoco
import numpy as np
from PIL import Image, ImageFont, ImageTk

from crowded import PHASES, dense_task_steps
from pick import camera_rgb, camera_transfer, draw_station, in_tray, initial_state, scene, task_steps
from targets import PARTS, dense_layout, resolve_request, random_parts, shuffled_layout
from vision import VisionSession, in_goal, overlay, resolve_visual


PHASE = {"Position": "移向目标", "Approach": "接近", "Close": "闭合夹爪", "Lift": "抬起",
         "Transfer": "移向托盘", "Lower": "下降", "Release": "释放", "Retract": "撤回",
         "ProbeApproach": "接近候选物体", "ProbePinch": "轻夹试探", "ProbeSlide": "上划测量",
         "ProbeRelease": "松开并撤回", "ProbeResult": "记录测量", **PHASES}
PAPER, INK, MUTED, TEAL = "#f3f5f2", "#163632", "#466560", "#08776e"


def resolve(text, parts, mailbox, resolver=resolve_request):
    try:
        mailbox.put(resolver(text, parts))
    except Exception as exc:
        mailbox.put(str(exc))


def side_camera():
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 55, -18, .345
    return camera


def render_side(renderer, model, data, camera):
    # Follow horizontal travel only. A fixed vertical reference shows the full lift.
    camera.lookat[:] = (*data.body("carriage").xpos[:2], .088)
    renderer.update_scene(data, camera=camera)
    frame = Image.fromarray(renderer.render())
    margin = (frame.width - frame.height) // 2
    left, right = data.geom("left_pad").xpos, data.geom("right_pad").xpos
    pad_size = model.geom("left_pad").size
    tip_height = min(left[2], right[2]) - pad_size[2]
    opening = np.linalg.norm(right - left) - 2 * pad_size[0]
    readout = f"侧视　指尖离桌 {tip_height*1000:.0f} mm　开口 {opening*1000:.0f} mm"
    return frame.crop((margin, 0, margin + frame.height, frame.height)), readout


class PickWindow:
    def __init__(self, root, instruction=None, vision=False):
        self.root = root
        root.title("MuJoCo · 实时抓取工作台")
        root.geometry(f"{min(960, root.winfo_screenwidth() - 40)}x{min(700, root.winfo_screenheight() - 90)}")
        root.minsize(620, 480)
        root.configure(background=PAPER)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.rng = Random()
        self.dense = True
        self.camera_only = vision
        self.vision = self.plan = None
        self.parts = dense_layout(random_parts(self.rng), self.rng)
        self.model = scene(self.parts, dense=True)
        self.renderer = self.make_renderer(self.model)
        self.label_font = ImageFont.load_default(size=19)
        self.data = initial_state(self.model)
        self.target = self.steps = self.timer = self.mailbox = None
        self.paused = False
        self.image = self.photo = self.side_image = self.side_photo = None
        self.side_camera = side_camera()

        root.option_add("*Font", ("Microsoft YaHei UI", 10))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background=PAPER)
        style.configure("TLabel", background=PAPER, foreground=INK, font=("Microsoft YaHei UI", 10))
        style.configure("Headline.TLabel", font=("Microsoft YaHei UI", 19, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TButton", padding=(12, 6), font=("Microsoft YaHei UI", 10))
        style.configure("Start.TButton", background=TEAL, foreground="white")
        style.map("Start.TButton", background=[("disabled", "#526b67"), ("active", "#065f58")])
        header = ttk.Frame(root, padding=(18, 10))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="实时抓取工作台", style="Headline.TLabel").pack(side="left")
        self.layout_name = tk.StringVar(value="仅相机画面" if vision else "随机密排")
        self.layout_menu = ttk.Combobox(header, textvariable=self.layout_name,
                                        values=("仅相机画面", "随机密排", "分散摆放"), width=10, state="readonly")
        self.layout_menu.pack(side="left", padx=12)
        self.layout_menu.bind("<<ComboboxSelected>>", self.switch_layout)
        self.annotations = tk.BooleanVar(value=True)
        self.show_side = tk.BooleanVar(value=True)
        self.phase = tk.StringVar(value="就绪")
        self.crowded_process = None
        self.conveyor_process = None
        ttk.Button(header, text="流水线分拣", command=self.open_conveyor).pack(side="right", padx=(6,0))
        ttk.Button(header, text="拥挤料盘实验", command=self.open_crowded).pack(side="right", padx=(8,0))
        ttk.Label(header, textvariable=self.phase, style="Muted.TLabel").pack(side="right")

        self.views = ttk.Frame(root)
        self.views.grid(row=1, column=0, sticky="nsew", padx=18)
        self.views.columnconfigure(0, weight=3)
        self.views.rowconfigure(1, weight=1)
        self.view_controls = ttk.Frame(self.views)
        ttk.Label(self.view_controls, text="视觉输入 · 俯视").pack(side="left", padx=(0, 8))
        ttk.Checkbutton(self.view_controls, text="显示标记", variable=self.annotations,
                        command=self.draw).pack(side="left")
        ttk.Checkbutton(self.view_controls, text="夹爪侧视", variable=self.show_side,
                        command=self.change_views).pack(side="left", padx=6)
        self.canvas = tk.Canvas(self.views, background="#171e22", highlightthickness=0, width=350, height=220)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.image_id = self.canvas.create_image(0, 0, anchor="center")
        self.canvas.bind("<Configure>", lambda event: self.fit_image())
        self.side_readout = tk.StringVar()
        self.side_label = ttk.Label(self.views, textvariable=self.side_readout, style="Muted.TLabel")
        self.side_canvas = tk.Canvas(self.views, background="#171e22", highlightthickness=0, width=240, height=220)
        self.side_id = self.side_canvas.create_image(0, 0, anchor="center")
        self.side_canvas.bind("<Configure>", lambda event: self.fit_side())

        panel = ttk.Frame(root, padding=(18, 8, 18, 14))
        panel.grid(row=2, column=0, sticky="ew")
        panel.columnconfigure(0, weight=1)
        strip = ttk.Frame(panel)
        strip.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        self.telemetry = tk.StringVar(value="仿真 0.00 s")
        ttk.Label(strip, textvariable=self.telemetry, style="Muted.TLabel").pack(side="left")
        ttk.Button(strip, text="重置场景", command=self.reset).pack(side="right")
        self.pause_button = ttk.Button(strip, text="暂停", state="disabled", command=self.toggle_pause)
        self.pause_button.pack(side="right", padx=6)
        self.shuffle_button = ttk.Button(strip, text="打乱位置", command=self.shuffle)
        self.shuffle_button.pack(side="right", padx=(4, 0))
        self.generate_button = ttk.Button(strip, text="随机生成", command=self.generate)
        self.generate_button.pack(side="right")
        ttk.Label(panel, text="抓取指令").grid(row=1, column=0, sticky="w")
        self.text = tk.StringVar(value=instruction or "最小的蓝色方块")
        self.entry = ttk.Entry(panel, textvariable=self.text, font=("Microsoft YaHei UI", 13))
        self.entry.grid(row=2, column=0, sticky="ew", ipady=4, pady=4)
        self.entry.bind("<Return>", lambda event: self.submit())
        self.start_button = ttk.Button(panel, text="执行抓取", style="Start.TButton", command=self.submit)
        self.start_button.grid(row=2, column=1, padx=(8, 0), sticky="ns", pady=4)
        self.message = tk.StringVar(value="桌上有 8 个随机物体。输入中文指令或画面中的编号，按回车抓取。")
        self.feedback = ttk.Label(panel, textvariable=self.message, style="Muted.TLabel", wraplength=780)
        self.feedback.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.options = ttk.Frame(panel)
        self.options.grid(row=4, column=0, columnspan=2, sticky="w")
        self.measurement = tk.StringVar()
        ttk.Label(panel, textvariable=self.measurement, style="Muted.TLabel", wraplength=780).grid(
            row=5, column=0, columnspan=2, sticky="w")
        self.text.trace_add("write", self.clear_options)
        self.entry.focus_set()
        self.entry.selection_range(0, tk.END)
        if self.camera_only:
            self.start_camera()
        self.change_views()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def open_crowded(self):
        if self.crowded_process is not None and self.crowded_process.poll() is None:
            self.message.set("拥挤料盘对照窗口已打开，可在任务栏切换。")
            return
        # Keep this workbench's OpenGL context independent of the comparison window.
        self.crowded_process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("pick.py")), "--crowded"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def open_conveyor(self):
        if self.conveyor_process is not None and self.conveyor_process.poll() is None:
            self.message.set("流水线分拣窗口已打开，可在任务栏切换。")
            return
        self.conveyor_process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("pick.py")), "--conveyor"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    @staticmethod
    def make_renderer(model):
        model.vis.global_.offwidth = 880
        model.vis.global_.offheight = 440
        return mujoco.Renderer(model, 440, 880)

    def shuffle(self):
        arrange = dense_layout if self.dense else shuffled_layout
        self.change_scene(arrange(self.parts, self.rng), "位置已打乱，可以输入指令。", self.dense)

    def generate(self):
        parts = random_parts(self.rng)
        if self.dense:
            parts = dense_layout(parts, self.rng)
        self.change_scene(parts, "已生成 8 个新物体，可以输入指令抓取。", self.dense)

    def switch_layout(self, event=None):
        mode = self.layout_name.get()
        dense = mode != "分散摆放"
        parts = self.parts if self.dense else dense_layout(self.parts, self.rng)
        if not dense:
            parts = PARTS
        self.change_scene(parts, "已切换布局，可以输入指令。", dense, mode == "仅相机画面")

    def change_scene(self, parts, message, dense, camera_only=None):
        model = scene(parts, dense=dense)
        # MuJoCo frees GPU objects in the current OpenGL context. Close the old
        # renderer before creating a replacement that would become current.
        self.renderer.close()
        try:
            renderer = self.make_renderer(model)
        except Exception:
            self.renderer = self.make_renderer(self.model)
            self.layout_name.set("仅相机画面" if self.camera_only else "随机密排" if self.dense else "分散摆放")
            self.draw()
            self.message.set("新场景渲染失败，已恢复之前的画面。")
            return
        self.parts, self.model, self.renderer, self.dense = parts, model, renderer, dense
        if camera_only is not None:
            self.camera_only = camera_only
        self.reset()
        if not self.camera_only:
            self.message.set(message)

    def start_camera(self):
        self.root.title("MuJoCo · 仅相机画面抓取工作台")
        self.vision = VisionSession(lambda: camera_rgb(self.renderer, self.data),
                                    partial(camera_transfer, self.model, self.data))
        try:
            self.vision.scan()
            self.message.set(f"俯视相机识别出 {len(self.vision.objects)} 件物体。输入颜色、形状或视觉编号（如 V1）。")
        except ValueError as exc:
            self.message.set(str(exc))

    def change_views(self):
        if self.camera_only:
            self.view_controls.grid(row=0, column=0, sticky="w", pady=(0, 4))
        else:
            self.view_controls.grid_remove()
        if self.camera_only and self.show_side.get():
            self.views.columnconfigure(1, weight=2)
            self.side_label.grid(row=0, column=1, sticky="w", padx=(8, 0), pady=(0, 4))
            self.side_canvas.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        else:
            self.views.columnconfigure(1, weight=0)
            self.side_label.grid_remove()
            self.side_canvas.grid_remove()
            self.side_image = None
        self.draw()

    def draw_side(self):
        self.side_image, text = render_side(self.renderer, self.model, self.data, self.side_camera)
        self.side_readout.set(text)
        self.fit_side()

    def draw(self):
        if self.camera_only:
            rgb = camera_rgb(self.renderer, self.data)
            self.image = (overlay(rgb, self.vision.objects if self.vision.visible else [], self.plan, self.label_font)
                          if self.annotations.get() else Image.fromarray(rgb))
            if self.show_side.get():
                self.draw_side()
        else:
            self.image = draw_station(self.renderer, self.model, self.data, self.target, self.label_font, self.parts,
                                      center_labels=self.dense)
        self.fit_image()

    def fit_image(self):
        self.photo = self.fit_canvas(self.canvas, self.image_id, self.image)

    def fit_side(self):
        self.side_photo = self.fit_canvas(self.side_canvas, self.side_id, self.side_image)

    def fit_canvas(self, canvas, item, image):
        if image is None:
            return
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if min(w, h) < 2:
            return
        factor = min(w / image.width, h / image.height)
        size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
        photo = ImageTk.PhotoImage(image.resize(size, Image.Resampling.BILINEAR), master=self.root)
        canvas.coords(item, w / 2, h / 2)
        canvas.itemconfig(item, image=photo)
        return photo

    def clear_options(self, *_):
        for child in self.options.winfo_children():
            child.destroy()

    def set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.entry.configure(state=state)
        self.start_button.configure(state=state)
        self.shuffle_button.configure(state=state)
        self.generate_button.configure(state=state)
        self.layout_menu.configure(state="disabled" if busy else "readonly")

    def submit(self):
        if self.mailbox is not None or self.steps is not None:
            return
        self.clear_options()
        text = self.text.get().strip()
        if not text:
            self.message.set("请输入一个物体描述或编号。")
            return
        if self.target is not None and not self.dense:
            self.reset()
        if self.camera_only:
            try:
                self.vision.scan()
            except ValueError as exc:
                self.message.set(str(exc))
                self.draw()
                return
            available = [p for p in self.vision.objects if not in_goal(p)]
            if not available:
                self.message.set("画面中没有待抓物体，可以随机生成新的一桌。")
                return
        elif self.dense:
            available = [replace(p, x=float(self.data.body(p.id).xpos[0]), y=float(self.data.body(p.id).xpos[1]))
                         for p in self.parts if not in_tray(self.model, self.data, p)]
            if not available:
                self.message.set("这一桌已经全部入盘。点“随机生成”换一桌，或点“重置场景”再抓一次。")
                return
        else:
            available = self.parts
        self.set_busy(True)
        self.mailbox = Queue()
        self.phase.set("正在匹配目标")
        self.message.set("正在解析指令…")
        resolver = resolve_visual if self.camera_only else resolve_request
        Thread(target=resolve, args=(text, available, self.mailbox, resolver), daemon=True).start()
        self.timer = self.root.after(40, self.poll)

    def poll(self):
        self.timer = None
        try:
            answer = self.mailbox.get_nowait()
        except Empty:
            self.timer = self.root.after(40, self.poll)
            return
        self.mailbox = None
        if isinstance(answer, str):
            self.set_busy(False)
            self.phase.set("等待指令")
            self.entry.focus_set()
            self.message.set(answer)
            return
        candidates, order = answer
        if not self.camera_only:
            match_ids = {p.id for p in candidates}
            candidates = [p for p in self.parts if p.id in match_ids]
        if candidates and (order or len(candidates) == 1):
            self.start_task(candidates, order)
            return
        self.set_busy(False)
        self.phase.set("等待指令")
        self.entry.focus_set()
        if not candidates:
            self.message.set("待抓物体中没有符合描述的目标，请更换指令。")
        else:
            self.message.set("有多个目标符合描述，请点选一个或修改指令。")
            for i, part in enumerate(candidates):
                ttk.Button(self.options, text=f"{part.id}  {part.color}{part.shape}  {part.width_mm:.0f} mm",
                           command=lambda p=part: self.start_task([p])).grid(row=i // 4, column=i % 4,
                                                                         padx=(0, 4), pady=(4, 0))

    def start_task(self, candidates, order=None):
        self.clear_options()
        if not self.dense:
            self.data = initial_state(self.model)
        self.candidates = candidates
        self.order = order
        self.readings = {}
        self.measurement.set("")
        if self.camera_only:
            self.steps = self.vision.task(candidates[0])
        else:
            planner = dense_task_steps if self.dense else task_steps
            self.steps = planner(self.model, self.data, candidates, order, self.parts, self.readings)
        self.set_busy(True)
        if not order:
            self.message.set(f"目标 {candidates[0].describe()}")
        self.pause_button.configure(state="normal", text="暂停")
        self.paused = False
        self.started = monotonic() - self.data.time
        self.advance()

    def advance(self):
        self.timer = None
        try:
            frame = next(self.steps)
        except ValueError as exc:
            self.steps = None
            self.set_busy(False)
            self.pause_button.configure(state="disabled")
            self.phase.set("已停手")
            self.message.set(str(exc))
            self.plan = None
            self.draw()
            self.entry.focus_set()
            return
        except StopIteration as done:
            self.target, result = done.value
            self.steps = None
            self.set_busy(False)
            self.pause_button.configure(state="disabled")
            self.phase.set("已完成" if result["ok"] else "抓取失败")
            if self.camera_only:
                self.plan = None
                moved = f"已暂存 {result['moved']}。" if result["moved"] else ""
                outcome = "已从新画面确认入盘" if result["ok"] else "未能从新画面确认入盘"
                self.message.set(f"{self.target.id} {outcome}。{moved}可以继续输入指令。")
                self.draw()
                self.entry.focus_set()
                return
            outcome = "已送入托盘" if result["ok"] else "未通过入盘验收"
            moved = result.get("moved")
            detail = f"已暂存 {moved}。" if moved else ""
            again = "可继续指定桌上的物体。" if self.dense else "再次抓取将复位本局布局。"
            self.message.set(f"{self.target.id} {outcome}。{detail}最大升高 {result['peak_mm']:.1f} mm，"
                             f"其他物体最大位移 {result['neighbor_mm']:.1f} mm。{again}")
            self.draw()
            self.entry.focus_set()
            return
        if self.camera_only:
            self.plan = frame
            self.target = frame.active
            self.phase.set("撤回并重新观察" if frame.phase == "Reobserve" else PHASE[frame.phase])
            action = f"为 {self.candidates[0].id} 移开 {self.target.id}" if frame.parking else f"抓取 {self.target.id}"
            self.message.set(f"{action} · {frame.angle}°　黄圈是观测起点，绿框是计划落指位置，十字是放置点。")
            self.telemetry.set(f"RGB 俯视　仿真 {self.data.time:.1f} s")
        elif self.dense:
            self.target, phase = frame.active, frame.phase
            self.phase.set(PHASE[phase])
            if phase.startswith("Probe"):
                self.message.set(f"试测 {self.target.id}（{self.candidates.index(self.target)+1}/{len(self.candidates)}）")
                if phase == "ProbeResult":
                    self.show_readings()
            elif frame.parking:
                goal = "为试测腾出空间" if self.order else f"为抓取 {self.candidates[0].id} 腾出空间"
                self.message.set(f"{goal}：将 {self.target.id}（{self.target.color}色{self.target.shape}）移到棕色暂存盘。")
            else:
                paths = "　".join(f"{angle}° " + ("被 " + "、".join(ids) + " 挡住" if ids else "可抓")
                                  for angle, ids in frame.blocked.items())
                self.message.set(f"{self.target.id} · {self.target.color}色{self.target.shape}　{paths}")
            self.telemetry.set(f"仿真 {self.data.time:.1f} s   当前 {self.target.id}")
        else:
            self.target, phase, rise = frame
            self.update_standard(phase, rise)
        self.draw()
        wait = max(1, round(1000 * (self.started + self.data.time + .04 - monotonic())))
        self.timer = self.root.after(wait, self.advance)

    def update_standard(self, phase, rise):
        self.phase.set(PHASE[phase])
        if self.order:
            if phase.startswith("Probe"):
                index = self.candidates.index(self.target) + 1
                self.message.set(f"试测 {index}/{len(self.candidates)}   {self.target.id} "
                                 f"{self.target.color}色{self.target.shape} · {PHASE[phase]}")
            else:
                self.message.set(f"根据实测选中 {self.target.id}，指面滑动摩擦系数约 {self.readings[self.target.id]:.3f}。")
            if phase == "ProbeResult":
                self.show_readings()
        self.telemetry.set(f"仿真 {self.data.time:.2f} s     当前 {self.target.id}     升高 {rise * 1000:.1f} mm")

    def show_readings(self):
        values = [f"{key}  {value:.3f}" if value is not None else f"{key}  样本不足"
                  for key, value in self.readings.items()]
        self.measurement.set("实测 μ     " + "     ".join(values))

    def cancel_timer(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def toggle_pause(self):
        if self.steps is None:
            return
        self.paused = not self.paused
        if self.paused:
            self.cancel_timer()
            self.phase.set("已暂停")
            self.pause_button.configure(text="继续")
        else:
            self.started = monotonic() - self.data.time
            self.pause_button.configure(text="暂停")
            self.advance()

    def reset(self):
        self.cancel_timer()
        self.mailbox = self.steps = self.target = None
        self.plan = self.vision = None
        self.paused = False
        self.clear_options()
        self.data = initial_state(self.model)
        self.set_busy(False)
        self.pause_button.configure(state="disabled", text="暂停")
        self.phase.set("就绪")
        self.measurement.set("")
        self.message.set("场景已重置，可执行下一条指令。")
        self.telemetry.set("仿真 0.00 s")
        if self.camera_only:
            self.start_camera()
        else:
            self.root.title("MuJoCo · 实时抓取工作台")
        self.change_views()
        self.entry.focus_set()

    def close(self):
        self.cancel_timer()
        self.renderer.close()
        self.root.destroy()


def run_gui(instruction=None, vision=False):
    root = tk.Tk()
    PickWindow(root, instruction, vision)
    root.mainloop()
