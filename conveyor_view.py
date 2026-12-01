"""Desktop controls for the continuously running RGB sorting line."""

import time
import tkinter as tk
from tkinter import ttk

import mujoco
from PIL import Image, ImageDraw, ImageFont, ImageTk

from conveyor import BeltPlant, PICK_MIN, PICK_MAX, SPEED, SLOTS, Sorter, parse_rule
from pick import CAMERA_HEIGHT_M, camera_rgb
from pick_gui import side_camera, render_side


class ConveyorWindow:
    def __init__(self, root, instruction=None):
        self.root = root
        root.title("MuJoCo · 流水线视觉分拣")
        root.geometry(f"{min(1120, root.winfo_screenwidth()-40)}x{min(680, root.winfo_screenheight()-85)}")
        root.minsize(740, 470)
        root.option_add("*Font", ("Microsoft YaHei UI", 10))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.font = ImageFont.load_default(size=17)
        self.side = side_camera()
        self.rule_text = tk.StringVar(value=instruction or "蓝色方块")
        self.status = tk.StringVar()
        self.counts = tk.StringVar()
        self.note = tk.StringVar()
        self.side_text = tk.StringVar()
        self.timer = self.renderer = self.sorter = None
        self.running = False
        header = ttk.Frame(root, padding=(14,12))
        header.grid(row=0, sticky="ew")
        ttk.Label(header, text="流水线视觉分拣", font=("Microsoft YaHei UI",18,"bold")).pack(side="left")
        ttk.Label(header, textvariable=self.status).pack(side="right")
        views = ttk.Frame(root, padding=(14,0))
        views.grid(row=1, sticky="nsew")
        views.columnconfigure(0, weight=3)
        views.columnconfigure(1, weight=2)
        views.rowconfigure(1, weight=1)
        ttk.Label(views, text="俯视 RGB　　来料  →  抓取区  →  出料").grid(row=0,column=0,sticky="w")
        ttk.Label(views, textvariable=self.side_text).grid(row=0,column=1,sticky="w",padx=6)
        self.canvases, self.items = [], []
        for column, width in enumerate((380,235)):
            canvas = tk.Canvas(views, width=width, height=240, bg="#1a2226", highlightthickness=0)
            canvas.grid(row=1,column=column,sticky="nsew",padx=(0,6) if not column else 0)
            self.items.append(canvas.create_image(0,0,anchor="center"))
            self.canvases.append(canvas)
        self.images, self.photos = [], []
        views.bind("<Configure>",lambda _: root.after_idle(self.fit))
        controls = ttk.Frame(root, padding=(14,10))
        controls.grid(row=2, sticky="ew")
        controls.columnconfigure(0,weight=1)
        ttk.Label(controls,textvariable=self.counts).grid(row=0,column=0,columnspan=3,sticky="w",pady=(0,9))
        ttk.Label(controls,text="持续筛选条件（例如：蓝色方块、大于 40 毫米的红球）").grid(row=1,column=0,columnspan=3,sticky="w")
        self.entry = ttk.Entry(controls,textvariable=self.rule_text,font=("Microsoft YaHei UI",13))
        self.entry.grid(row=2,column=0,sticky="ew",ipady=4,pady=4)
        self.entry.bind("<Return>",lambda _: self.toggle())
        self.play = ttk.Button(controls, text="开始分拣", command=self.toggle)
        self.play.grid(row=2,column=1,sticky="ns",padx=5)
        ttk.Button(controls,text="重置流水线",command=self.reset).grid(row=2,column=2,sticky="ns")
        ttk.Label(controls,textvariable=self.note,wraplength=860).grid(row=3,column=0,columnspan=3,sticky="w")
        self.reset()
        root.protocol("WM_DELETE_WINDOW",self.close)

    def stop(self):
        self.running = False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def reset(self):
        self.stop()
        if self.renderer is not None:
            self.renderer.close()
        self.plant = BeltPlant()
        self.renderer = mujoco.Renderer(self.plant.model,440,880)
        self.sorter = None
        self.play.configure(text="开始分拣")
        self.entry.configure(state="normal")
        self.note.set("输入一次条件后开始。下方青色收料台可放 4 件，满盘会自动换盘。")
        self.draw()
        self.entry.focus_set()

    def toggle(self):
        if self.running:
            self.stop()
            self.play.configure(text="继续分拣")
            self.draw()
            return
        if self.sorter is None:
            try:
                rule = parse_rule(self.rule_text.get())
            except ValueError as exc:
                self.note.set(str(exc))
                return
            self.sorter = Sorter(self.plant, self.capture, rule)
            self.entry.configure(state="disabled")
        self.running = True
        self.play.configure(text="暂停")
        self.tick()

    def capture(self):
        return camera_rgb(self.renderer,self.plant.data)

    def tick(self):
        self.timer = None
        start = time.monotonic()
        self.sorter.advance(.08)
        self.draw()
        self.timer = self.root.after(max(1, round(1000*(.08-time.monotonic()+start))),self.tick)

    def draw(self):
        frame = Image.fromarray(self.capture())
        draw = ImageDraw.Draw(frame)
        w,h = frame.size
        scale = h/CAMERA_HEIGHT_M
        for x in (PICK_MIN,PICK_MAX):
            u = w/2+x*scale
            for v in (h/2-.14*scale,h/2-.025*scale):
                draw.line((u,v-4,u,v+4),fill="white",width=2)
        s = self.sorter
        now = self.plant.data.time
        if s:
            for t in s.tracks.values():
                if t.hits < 2 or now-t.time > .4:
                    continue
                p = t.sample
                u,v = w/2+t.x_at(now)*scale,h/2-p.y*scale
                if s.rule.accepts(p):
                    radius = max(p.half_x,p.half_y)*scale+3
                    draw.ellipse((u-radius,v-radius,u+radius,v+radius),outline="#ffea76",width=2)
                draw.text((u,v),p.id,font=self.font,anchor="mm",fill="white",stroke_width=1,stroke_fill="#223239")
            info = s.rule.describe()
            if s.target:
                info += f"　当前 {s.target.sample.id}"
            if s.last_event:
                info += "　｜　" + s.last_event
            self.note.set(info)
        closeup, label = render_side(self.renderer,self.plant.model,self.plant.data,self.side)
        self.side_text.set(label)
        state = (s.phase if self.running else "已暂停") if s else "就绪"
        self.status.set(f"{state}　　带速 {SPEED*1000:g} mm/s　　仿真 {now:.1f} s")
        self.counts.set(f"已收料 {s.picked if s else 0} 件　　 放行 {s.passed if s else 0} 件　　 "
                        f"漏抓 {s.missed if s else 0} 件　　 台面 {len(s.slots) if s else 0}/{len(SLOTS)}　　 "
                        f"已换盘 {s.batches if s else 0} 次")
        self.images = [frame,closeup]
        self.fit()

    def fit(self):
        if not self.root.winfo_exists():
            return
        photos = []
        for canvas,item,image in zip(self.canvases,self.items,self.images):
            w,h = canvas.winfo_width(),canvas.winfo_height()
            scale = min(w/image.width,h/image.height)
            size = max(1,round(image.width*scale)), max(1,round(image.height*scale))
            photo = ImageTk.PhotoImage(image.resize(size,Image.Resampling.BILINEAR),master=self.root)
            canvas.coords(item,w/2,h/2)
            canvas.itemconfigure(item,image=photo)
            photos.append(photo)
        self.photos = photos

    def close(self):
        self.stop()
        self.renderer.close()
        self.root.destroy()


def run(instruction=None):
    root = tk.Tk()
    ConveyorWindow(root,instruction)
    root.mainloop()
