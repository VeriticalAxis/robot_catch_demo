"""Live synchronized comparison and GIF export, both rendered from MuJoCo states."""

import csv
import math
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from crowded import (AXES, CASES, PHASES, STRATEGIES, View, check_directions, finger_paths,
                     initial_state, layout, scene, trial_steps)


WIDTH, HEIGHT = 400, 280
CARD_H = HEIGHT + 104
PAPER, INK, MUTED = "#f2f4f0", "#173632", "#425d58"
RED, GREEN = "#ff7871", "#65edb6"


def font(size):
    for path in (Path("C:/Windows/Fonts/msyh.ttc"),
                 Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def outcome(result):
    if result["clean"]:
        return "已移障并入盘" if result["moved"] else "无扰入盘"
    if result["status"] == "stopped":
        return "停在上方"
    if result["delivered"]:
        return "已入盘，发生扰动"
    return "移障失败" if result["status"] == "failed_relocation" else "未完成抓取"


class Lane:
    def __init__(self, model, parts, strategy):
        self.data = initial_state(model)
        self.run = trial_steps(model, self.data, parts, strategy)
        blocked = check_directions(model, self.data, parts[0], parts)
        self.view = View(parts[0], "Inspect", blocked)
        self.result = None

    def advance_to(self, end_time):
        while self.result is None and self.data.time < end_time:
            try:
                self.view = next(self.run)
            except StopIteration as done:
                self.result = done.value


class Comparison:
    def __init__(self, case, seed):
        self.parts = layout(case, seed)
        self.model = scene(self.parts, wrist=True)
        self.lanes = {k: Lane(self.model,self.parts,k) for k in STRATEGIES}
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.title_font, self.body_font, self.small_font = font(20), font(15), font(13)
        self.camera = self.model.camera("station").id
        self.focal = HEIGHT / (2 * math.tan(math.radians(self.model.cam_fovy[self.camera]) / 2))

    def close(self):
        self.renderer.close()

    def advance_to(self, end_time):
        for lane in self.lanes.values():
            lane.advance_to(end_time)

    @property
    def finished(self):
        return all(lane.result is not None for lane in self.lanes.values())

    def pixel(self, data, xyz):
        vector = data.cam_xmat[self.camera].reshape(3,3).T @ (xyz-data.cam_xpos[self.camera])
        return WIDTH/2-self.focal*vector[0]/vector[2], HEIGHT/2+self.focal*vector[1]/vector[2]

    def camera_view(self, lane):
        data, view = lane.data, lane.view
        self.renderer.update_scene(data, camera="station")
        image = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(image)
        for part in self.parts:
            center = data.body(part.id).xpos
            u, v = self.pixel(data,center)
            # Place labels on the outside of the cluster so nearby objects stay visible.
            dx = 0 if part == self.parts[0] else (-10 if u < self.pixel(data,data.body("T").xpos)[0] else 10)
            dy = 15 if part == self.parts[0] else -14
            draw.text((u+dx,v+dy),part.id,font=self.small_font,fill="#fff49c" if part == view.active else "white",
                      stroke_width=1,stroke_fill="#182b30",anchor="mm")
        if view.phase in ("Inspect","Rotate","Position"):
            z = view.active.width_mm/1000 + .004
            for angle in AXES:
                color = RED if view.blocked[angle] else GREEN
                for lo,hi in finger_paths(self.model,data,view.active,angle):
                    vertices = [self.pixel(data,np.array([x,y,z]))
                                for x,y in ((lo[0],lo[1]),(lo[0],hi[1]),(hi[0],hi[1]),(hi[0],lo[1]))]
                    draw.line(vertices+[vertices[0]], fill=color, width=2)
        for body, text in (("tray","目标盘"),("parking","暂存盘")):
            x,y,z = data.body(body).xpos
            u,v = self.pixel(data,np.array([x,y-.059,z]))
            draw.text((u,v+6),text,font=self.small_font,fill="white",stroke_width=1,stroke_fill="#273633",anchor="mt")
        return image

    def frame(self):
        board = Image.new("RGB",(3*WIDTH+12,CARD_H),PAPER)
        draw = ImageDraw.Draw(board)
        for i,(key,lane) in enumerate(self.lanes.items()):
            left = i*(WIDTH+6)
            view, result = lane.view, lane.result
            draw.text((left+7,3),STRATEGIES[key],fill=INK,font=self.title_font)
            yaw = math.degrees(float(lane.data.joint("yaw").qpos[0]))
            draw.text((left+WIDTH-6,10),f"{lane.data.time:.1f} s   {yaw:.0f}°",fill=MUTED,
                      font=self.small_font,anchor="ra")
            board.paste(self.camera_view(lane),(left,34))
            y = HEIGHT+38
            if result:
                phase = outcome(result)
            elif view.parking:
                phase = f"移障 {view.active.id} → 暂存盘 · {PHASES[view.phase]}"
            else:
                phase = f"{view.active.id} · {PHASES[view.phase]}"
            draw.text((left+6,y),phase,font=self.body_font,fill=INK)
            directions = []
            for angle in AXES:
                ids = "、".join(view.blocked[angle])
                directions.append(f"{angle}° {'受阻 '+ids if ids else '可用'}")
            draw.text((left+6,y+23),"    ".join(directions),font=self.small_font,fill=MUTED)
            if result:
                hits = result["unintended_contacts"] or "无"
                detail = f"误碰 {hits} · 最大非预期位移 {result['max_unintended_mm']:.1f} mm"
            elif view.angle is not None:
                detail = f"执行 {view.angle}° 夹取"
            else:
                detail = "红框受阻，绿框可用"
            draw.text((left+6,y+44),detail,font=self.small_font,fill=MUTED)
        return board


def export_gif(case, seed, path):
    compare = Comparison(case, seed)
    images = []
    try:
        elapsed = 0.
        while True:
            compare.advance_to(elapsed)
            images.append(compare.frame().resize((969,307),Image.Resampling.LANCZOS))
            if compare.finished:
                break
            elapsed += .16
    finally:
        compare.close()
    images[0].save(path,save_all=True,append_images=images[1:],loop=0,
                   duration=[160]*(len(images)-1)+[1400],disposal=2)


class CrowdedWindow:
    def __init__(self, root):
        self.root = root
        root.title("MuJoCo · 拥挤料盘对照实验")
        root.geometry(f"{min(1260,root.winfo_screenwidth()-50)}x{min(630,root.winfo_screenheight()-85)}")
        root.minsize(730,440)
        root.configure(bg=PAPER)
        root.columnconfigure(0,weight=1)
        root.rowconfigure(2,weight=1)
        style = ttk.Style(root)
        style.theme_use("clam")
        root.option_add("*Font",("Microsoft YaHei UI",10))
        style.configure("TFrame",background=PAPER)
        style.configure("TLabel",background=PAPER,foreground=INK,font=("Microsoft YaHei UI",10))
        style.configure("TButton",padding=(9,5),font=("Microsoft YaHei UI",10))
        header = ttk.Frame(root,padding=(14,10))
        header.grid(sticky="ew")
        ttk.Label(header,text="拥挤料盘对照实验",font=("Microsoft YaHei UI",18,"bold")).pack(side="left")
        self.workbench = None
        ttk.Button(header, text="输入指令抓取", command=self.open_workbench).pack(side="left", padx=12)
        ttk.Label(header,text="任务：把蓝色方块 T 放进目标盘").pack(side="right")
        bar = ttk.Frame(root,padding=(14,2,14,6))
        bar.grid(row=1,sticky="ew")
        self.case = tk.StringVar(value=CASES["both"])
        menu = ttk.Combobox(bar,textvariable=self.case,values=list(CASES.values()),state="readonly",width=10)
        menu.pack(side="left")
        menu.bind("<<ComboboxSelected>>",lambda event:self.reload())
        self.seed = 43
        self.seed_label = ttk.Label(bar)
        self.seed_label.pack(side="left",padx=5)
        ttk.Button(bar,text="换一组布局",command=self.next_layout).pack(side="left")
        ttk.Button(bar,text="20 组实验结果",command=self.show_scores).pack(side="right")
        self.play = ttk.Button(bar,text="开始对照",command=self.toggle)
        self.play.pack(side="right",padx=6)
        ttk.Button(bar,text="重置本组",command=self.reload).pack(side="right")
        self.canvas=tk.Canvas(root,bg=PAPER,highlightthickness=0)
        self.canvas.grid(row=2,sticky="nsew",padx=8)
        self.image_id=self.canvas.create_image(0,0,anchor="center")
        self.canvas.bind("<Configure>",lambda event:self.fit())
        self.note=tk.StringVar()
        ttk.Label(root,textvariable=self.note,wraplength=880).grid(row=3,sticky="w",padx=15,pady=8)
        self.compare=self.timer=self.image=self.photo=None
        self.reload()
        root.protocol("WM_DELETE_WINDOW",self.close)

    def open_workbench(self):
        if self.workbench is None or self.workbench.poll() is not None:
            self.workbench = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("pick.py")), "--gui"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self.note.set("实时抓取工作台已打开，可在任务栏切换。")

    def stop(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer=None

    def reload(self):
        self.stop()
        if self.compare is not None:
            self.compare.close()
        case=next(k for k,v in CASES.items() if v==self.case.get())
        self.compare=Comparison(case,self.seed)
        self.elapsed=0.
        self.seed_label.configure(text=f"种子 {self.seed}")
        self.play.configure(text="开始对照")
        self.note.set("三栏从同一布局开始。点“开始对照”，观察实际腕角和挡住手指的红球编号。")
        self.draw()

    def next_layout(self):
        self.seed+=1
        self.reload()

    def fit(self):
        if self.image is None: return
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        if min(w,h)<2: return
        scale=min(w/self.image.width,h/self.image.height)
        image=self.image.resize((max(1,round(self.image.width*scale)),max(1,round(self.image.height*scale))),
                                Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(image,master=self.root)
        self.canvas.coords(self.image_id,w/2,h/2)
        self.canvas.itemconfigure(self.image_id,image=self.photo)

    def draw(self):
        self.image=self.compare.frame()
        self.fit()

    def toggle(self):
        if self.timer is not None:
            self.stop()
            self.play.configure(text="继续")
            return
        if self.compare.finished:
            self.reload()
        self.started=time.monotonic()-self.elapsed
        self.play.configure(text="暂停")
        self.note.set("0° 为左右夹取，90° 为前后夹取。主动移障时只允许搬动选中的红球。")
        self.tick()

    def tick(self):
        self.timer=None
        self.elapsed=time.monotonic()-self.started
        self.compare.advance_to(self.elapsed)
        self.draw()
        if self.compare.finished:
            self.play.configure(text="重新播放")
            self.note.set("本组结束。各栏保留最终画面、误碰对象和最大非预期位移。")
        else:
            self.timer=self.root.after(55,self.tick)

    def show_scores(self):
        window=tk.Toplevel(self.root)
        window.title("20 组配对实验结果")
        path=Path(__file__).with_name("results")/"crowded_trials.csv"
        if not path.exists():
            ttk.Label(window,text="请运行 python crowded.py 生成实验数据。",padding=15).pack()
            return
        with path.open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        frame=ttk.Frame(window,padding=14)
        frame.pack()
        headers=("策略","可直接抓取：无扰入盘","双向受阻：正确停手","双向受阻：无扰入盘","发生误碰")
        for j,title in enumerate(headers):
            ttk.Label(frame,text=title).grid(row=0,column=j,padx=7,pady=6)
        for i,(key,name) in enumerate(STRATEGIES.items(),1):
            group=[r for r in rows if r["strategy"]==key]
            free=[r for r in group if r["case"]!="both"]
            blocked=[r for r in group if r["case"]=="both"]
            cells=[name, f"{sum(int(r['clean']) for r in free)}/{len(free)}",
                   f"{sum(int(r['correct_stop']) for r in blocked)}/{len(blocked)}",
                   f"{sum(int(r['clean']) for r in blocked)}/{len(blocked)}",
                   f"{sum(bool(r['unintended_contacts']) for r in group)}/{len(group)}"]
            for j,text in enumerate(cells):
                ttk.Label(frame,text=text).grid(row=i,column=j,pady=6)
        ttk.Label(frame,text="无扰入盘要求目标已送达、无误碰且非预期位移 ≤ 3 mm。").grid(
            row=4,column=0,columnspan=5,sticky="w",pady=6)

    def close(self):
        self.stop()
        self.compare.close()
        self.root.destroy()


def run():
    root=tk.Tk()
    CrowdedWindow(root)
    root.mainloop()
