"""Run with uv run --locked python playground.py. All Python runs locally."""

import io
import keyword
import os
import sys
import time
import tkinter as tk
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import font

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from sisyphus.console import EXAMPLES, Session
from sisyphus.motor import GAITS
from sisyphus.reversals import make_body
from sisyphus.view import side_camera

BG, PANEL, INK, SOFT = "#14191e", "#202830", "#f0eee6", "#a9b5bf"
DARK, TEAL, GOLD, EDGE = "#0e1419", "#81dfc7", "#efbd7c", "#35434f"
WIDTH, HEIGHT = 736, 414
COLORS = dict(
    push=TEAL, slide="#e3836e", catch="#d6845e", rise=GOLD, pause="#b5a7ed", transition="#86b9ed"
)
MONO = ("Menlo", 13)
LABEL = ("Helvetica Neue", 13, "bold")


def label(parent, text="", *, bg=BG, fg=INK, face=LABEL, **kwargs):
    return tk.Label(parent, text=text, bg=bg, fg=fg, font=face, bd=0, **kwargs)


def button(parent, text, command, *, accent=False):
    color = TEAL if accent else PANEL
    widget = label(
        parent,
        text,
        bg=color,
        fg=DARK if accent else INK,
        padx=12,
        pady=7,
        cursor="pointinghand" if parent.tk.call("tk", "windowingsystem") == "aqua" else "hand2",
    )
    widget.bind("<Enter>", lambda _: widget.configure(bg="#a6efdb" if accent else EDGE))
    widget.bind("<Leave>", lambda _: widget.configure(bg=color))
    widget.bind("<Button-1>", lambda _: command())
    return widget


def menu(parent, choices, pick):
    for old in parent.winfo_children():
        old.destroy()
    items = tk.Menu(parent, tearoff=False)
    for choice in choices:
        items.add_command(label=choice, command=lambda x=choice: pick(x))
    items.tk_popup(parent.winfo_rootx(), parent.winfo_rooty() + parent.winfo_height())


class View:
    """A separate MuJoCo scene for scrubbing. Never rewind the live controller."""

    def __init__(self, config):
        self.body = make_body(
            "combined", mass=config["mass"], seed=config["seed"], slope=config["slope"]
        )
        model = self.body.model
        model.cam_fovy[0] = 32
        model.vis.quality.shadowsize = 1024
        self.renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

    def image(self, frame, slope):
        d = self.body.data
        d.time, d.qpos[:], d.qvel[:] = frame[0], frame[1:17], frame[17:]
        mujoco.mj_forward(self.body.model, d)
        side_camera(self.renderer, d, slope=slope)
        data = f"P6\n{WIDTH} {HEIGHT}\n255\n".encode() + self.renderer.render().tobytes()
        return tk.PhotoImage(data=data, format="PPM")

    def close(self):
        self.renderer.close()


class Playground:
    def __init__(self, root, session, executor):
        self.root, self.session, self.executor = root, session, executor
        self.view = None
        self.pending = self.timer = None
        self.speed = 1
        self.motor = None
        root.title("Sisyphus   /   Motor playground")
        root.configure(bg=BG, padx=20, pady=16)
        root.resizable(False, False)
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", pady=(0, 14))
        label(top, "Sisyphus", face=("Georgia", 25, "bold")).pack(side="left")
        label(top, "  /  Motor playground", fg=SOFT, face=("Helvetica Neue", 16)).pack(side="left")
        button(top, "API guide", self.guide).pack(side="right")
        button(top, "Reset scene", self.reset).pack(side="right", padx=8)
        self.config = label(top, fg=SOFT, face=MONO)
        self.config.pack(side="right", padx=14)

        left = tk.Frame(root, bg=BG)
        left.pack(side="left", anchor="n")
        self.screen = tk.Canvas(left, width=WIDTH, height=HEIGHT, bg=DARK, highlightthickness=0)
        self.screen.pack()
        self.picture = self.screen.create_image(0, 0, anchor="nw")
        self.timeline = tk.Canvas(
            left, width=WIDTH, height=25, bg=BG, highlightthickness=0, cursor="hand2"
        )
        self.timeline.pack()
        for event in ("<Button-1>", "<B1-Motion>"):
            self.timeline.bind(event, self.seek)
        controls = tk.Frame(left, bg=BG)
        controls.pack(fill="x")
        self.play_button = button(controls, "Play", self.toggle)
        self.play_button.pack(side="left")
        button(controls, "End", self.end).pack(side="left", padx=6)
        self.rate = button(controls, "1×  ▾", self.speed_menu)
        self.rate.pack(side="left")
        self.clock = label(controls, fg=SOFT, face=MONO)
        self.clock.pack(side="left", padx=12)
        self.stats = label(controls, face=MONO)
        self.stats.pack(side="right")
        tk.Frame(left, height=1, bg=EDGE).pack(fill="x", pady=14)
        self.live = label(left, fg=SOFT, face=MONO)
        self.live.pack(anchor="w")
        self.actions = tk.Frame(left, bg=BG, height=34)
        self.actions.pack(fill="x", pady=(9, 0))

        right = tk.Frame(root, bg=BG, width=403, height=588)
        right.pack(side="right", padx=(20, 0), fill="y")
        right.pack_propagate(False)
        header = tk.Frame(right, bg=BG)
        header.pack(fill="x", pady=(0, 8))
        label(header, "Python", face=("Helvetica Neue", 16, "bold")).pack(side="left")
        self.examples = button(
            header, "Examples  ▾", lambda: menu(self.examples, EXAMPLES, self.load)
        )
        self.examples.pack(side="right")
        self.editor = tk.Text(
            right,
            bg=DARK,
            fg=INK,
            insertbackground=TEAL,
            selectbackground=EDGE,
            highlightthickness=0,
            bd=0,
            padx=12,
            pady=10,
            undo=True,
            wrap="none",
            height=16,
            font=MONO,
            spacing3=2,
        )
        self.editor.pack(fill="x")
        self.editor.configure(tabs=(font.Font(font=MONO).measure("    "),))
        for tag, color in (
            ("string", GOLD),
            ("comment", "#8b9cad"),
            ("name", TEAL),
            ("number", "#b5a7ed"),
        ):
            self.editor.tag_configure(tag, foreground=color)
        self.editor.bind("<KeyRelease>", lambda _: self.highlight())
        self.editor.bind("<Tab>", self.indent)
        self.editor.bind("<Return>", self.newline)
        bar = tk.Frame(right, bg=BG)
        bar.pack(fill="x", pady=10)
        self.run_button = button(bar, "▶  Run", self.run_editor, accent=True)
        self.run_button.pack(side="right")
        self.hint = label(bar, "⌘ ↵   Run selection or all", fg=SOFT)
        self.hint.pack(side="left")
        self.output = tk.Text(
            right,
            bg=PANEL,
            fg=INK,
            font=MONO,
            highlightthickness=0,
            bd=0,
            padx=12,
            pady=10,
            wrap="char",
            height=6,
            state="disabled",
        )
        self.output.pack(fill="both", expand=True)
        for key in ("<Command-Return>", "<Control-Return>"):
            self.editor.bind(key, self.run_editor)
            root.bind(key, self.run_editor)
        self.load("Pause and resume")
        self.refresh()
        self.log(
            "Ready. Run the example or use the controls\nbelow the scene. Variables persist between runs."
        )

    def newline(self, event):
        line = self.editor.get("insert linestart", "insert")
        indent = line[: len(line) - len(line.lstrip())]
        self.editor.insert(
            "insert", "\n" + indent + ("    " if line.rstrip().endswith(":") else "")
        )
        return "break"

    def indent(self, event):
        self.editor.insert("insert", "    ")
        return "break"

    def highlight(self):
        for tag in ("string", "comment", "name", "number"):
            self.editor.tag_remove(tag, "1.0", "end")
        code = self.editor.get("1.0", "end-1c")
        try:
            for t in tokenize.generate_tokens(io.StringIO(code).readline):
                tag = tokenize.tok_name[t.type].lower()
                if tag == "name" and not (
                    keyword.iskeyword(t.string) or t.string in ("reset", "motor", "print")
                ):
                    continue
                if tag in ("string", "comment", "name", "number"):
                    self.editor.tag_add(tag, "%d.%d" % t.start, "%d.%d" % t.end)
        except (tokenize.TokenError, IndentationError):
            pass

    def load(self, name):
        self.editor.edit_separator()
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", EXAMPLES[name])
        self.editor.edit_separator()
        self.examples.configure(text=name + "  ▾")
        self.highlight()
        self.editor.focus_set()

    def log(self, text):
        self.output.configure(state="normal")
        self.output.insert("end", text + "\n")
        self.output.delete("1.0", "end-300l")
        self.output.see("end")
        self.output.configure(state="disabled")

    def reset(self):
        if not self.pending:
            self.submit("restart()")

    def run_editor(self, event=None):
        if self.editor.tag_ranges("sel"):
            code = self.editor.get("sel.first", "sel.last")
        else:
            code = self.editor.get("1.0", "end-1c")
        self.submit(code)
        return "break"

    def submit(self, code):
        if self.pending or not code.strip():
            return
        self.stop()
        self.log("› " + (code if "\n" not in code else "Run Python"))
        self.hint.configure(text="Simulating…", fg=GOLD)
        self.run_button.configure(text="Busy")
        self.pending = self.executor.submit(self.session.run, code)
        self.root.after(20, self.poll)

    def poll(self):
        if not self.pending.done():
            self.root.after(30, self.poll)
            return
        self.stop()
        result = self.pending.result()
        self.pending = None
        self.hint.configure(text="⌘ ↵   Run selection or all", fg=SOFT)
        self.run_button.configure(text="▶  Run")
        self.log(result or "Done")
        self.refresh()

    def refresh(self):
        motor = self.session.motor
        state = motor.observe()
        if self.motor is not motor:
            self.motor = motor
            config = self.session.config
            self.slope = config["slope"]
            self.config.configure(
                text=f"Seed {config['seed']}   ·   {config['mass']:g} kg   ·   {self.slope:g}°"
            )
            if self.view:
                self.view.close()
            self.view = View(config)
            body = self.view.body
            self.frames = np.array([np.r_[0.0, body.data.qpos, body.data.qvel]])
            self.phases = np.array(["start"])
            self.index = 0
        start = len(self.frames) - 1
        if state.time_s > self.frames[-1, 0] + 0.001:
            trace = motor.trace()
            self.frames = np.vstack((self.frames[0], trace["frames"]))
            self.phases = np.concatenate((self.phases[:1], trace["phase"]))
            self.index = start
        self.live.configure(
            text=f"Motor at {state.time_s:.2f} s    /    {state.gait}    /    {state.phase}"
        )
        for child in self.actions.winfo_children():
            child.destroy()
        commands = []
        if "push" in state.available:
            commands += [("Push 2 s", "push(2)"), ("Until landing", "push()")]
        if "pause" in state.available:
            commands.append(("Pause 5 s", "pause()"))
        if "resume" in state.available:
            commands.append(("Resume Classic", "resume()"))
        if "recover" in state.available:
            label(self.actions, "Recover into", fg=SOFT).pack(side="left", padx=(0, 10))
            commands += [(name.title(), f'recover("{name}")') for name in GAITS]
        if not commands:
            label(self.actions, "Take ended. Reset the scene to try again.", fg=GOLD).pack(
                side="left"
            )
        for text, call in commands:
            button(self.actions, text, lambda x=call: self.submit("motor." + x)).pack(
                side="left", padx=(0, 6)
            )
        self.draw_track()
        self.draw(self.index)
        if start < len(self.frames) - 1:
            self.toggle()

    def draw_track(self):
        t = self.timeline
        t.delete("all")
        t.create_rectangle(0, 10, WIDTH, 15, fill=EDGE, outline="")
        n = len(self.frames) - 1
        if n:
            edges = [0, *np.flatnonzero(self.phases[1:-1] != self.phases[2:]) + 1, n]
            for a, b in zip(edges, edges[1:]):
                t.create_rectangle(
                    WIDTH * a / n,
                    10,
                    WIDTH * b / n,
                    15,
                    fill=COLORS[self.phases[a + 1]],
                    outline="",
                )
        self.marker = t.create_line(0, 4, 0, 21, fill=INK, width=3)

    def draw(self, i):
        self.index = i
        frame = self.frames[i]
        self.image = self.view.image(frame, self.slope)
        self.screen.itemconfigure(self.picture, image=self.image)
        phase = self.phases[i]
        self.stats.configure(
            text=f"{phase}    stone x {frame[14]:.2f} m", fg=COLORS.get(phase, INK)
        )
        self.clock.configure(text=f"{frame[0]:.2f} / {self.frames[-1, 0]:.2f} s")
        x = 1 + (WIDTH - 3) * i / max(1, len(self.frames) - 1)
        self.timeline.coords(self.marker, x, 4, x, 21)

    def stop(self):
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="Play")

    def toggle(self):
        if self.timer:
            self.stop()
        elif len(self.frames) > 1:
            if self.index == len(self.frames) - 1:
                self.draw(0)
            self.play_button.configure(text="Stop")
            self.origin = time.monotonic() - self.index * 0.02 / self.speed
            self.timer = self.root.after(15, self.tick)

    def tick(self):
        i = min(len(self.frames) - 1, round((time.monotonic() - self.origin) * self.speed / 0.02))
        if i != self.index:
            self.draw(i)
        if i == len(self.frames) - 1:
            self.stop()
            self.play_button.configure(text="Replay")
        else:
            self.timer = self.root.after(16, self.tick)

    def seek(self, event):
        self.stop()
        self.draw(round(np.clip(event.x / WIDTH, 0, 1) * (len(self.frames) - 1)))

    def end(self):
        self.stop()
        self.draw(len(self.frames) - 1)

    def speed_menu(self):
        def set_speed(speed):
            playing = bool(self.timer)
            self.stop()
            self.speed = speed
            self.rate.configure(text=f"{speed:g}×  ▾")
            if playing:
                self.toggle()

        menu(self.rate, (0.25, 0.5, 1, 2, 4, 8), set_speed)

    def guide(self):
        window = tk.Toplevel(self.root)
        window.title("Motor API")
        text = tk.Text(
            window,
            width=90,
            height=33,
            wrap="word",
            bg=DARK,
            fg=INK,
            font=MONO,
            padx=20,
            pady=16,
            highlightthickness=0,
        )
        scroll = tk.Scrollbar(window, command=text.yview)
        scroll.pack(side="right", fill="y")
        text.configure(yscrollcommand=scroll.set)
        text.pack(fill="both", expand=True)
        text.tag_configure("heading", font=("Helvetica Neue", 18, "bold"), foreground=TEAL)
        text.tag_configure("subhead", font=("Menlo", 14, "bold"), foreground=GOLD)
        text.tag_configure("code", background=PANEL)
        in_code = False
        for line in (Path(__file__).parent / "docs" / "api.md").read_text().splitlines():
            if line.startswith("```"):
                in_code = not in_code
            elif in_code:
                text.insert("end", line + "\n", "code")
            elif line.startswith("#"):
                text.insert(
                    "end",
                    line.lstrip("# ") + "\n",
                    "subhead" if line.startswith("###") else "heading",
                )
            else:
                text.insert("end", line + "\n")
        text.configure(state="disabled")
        text.focus_set()


def create_root():
    # uv's relocatable Python can look in the virtualenv for the Tcl scripts.
    for name in ("tcl", "tk"):
        directory = Path(sys.base_prefix) / "lib" / f"{name}{tk.TclVersion}"
        if directory.is_dir():
            os.environ.setdefault(f"{name.upper()}_LIBRARY", str(directory))
    return tk.Tk()


def main():
    root = create_root()
    with Rollout(nthread=4) as pool, ThreadPoolExecutor(max_workers=1) as executor:
        app = Playground(root, Session(pool, 4), executor)
        try:
            root.mainloop()
        finally:
            app.view.close()


if __name__ == "__main__":
    main()
