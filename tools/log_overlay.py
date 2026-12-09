"""Always-on-top log window in the console's light-gold style.

A frameless Tk window: white body, light-grey title bar with a gold rule,
drag by the bar, resize by the bottom-right grip, opacity slider, close.
It re-asserts HWND_TOPMOST so it stays above a borderless game window.
"""
import ctypes
import json
import os
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "runtime.log"
TAIL_LINES = 400
STATE = ROOT / "data" / "log_overlay.json"
PAUSE_FILE = ROOT / "data" / "pause.request"
RESUME_FILE = ROOT / "data" / "resume.request"


def _collapse_pause_countdown(lines):
    """Keep one line per pause episode and update its seconds in place."""
    def kind(line):
        if "强制暂停中：已暂停" in line:
            return "forced"
        if "暂停中：已暂停" in line:
            return "temporary"
        return ""

    collapsed = []
    index = -1
    for line in lines:
        current = kind(line)
        if current and index >= 0 and kind(collapsed[index]) == current:
            collapsed[index] = line
            continue
        collapsed.append(line)
        index = len(collapsed) - 1 if current else -1
    return collapsed


def main():
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.92)
    root.configure(bg="#ffffff")

    screen_w = root.winfo_screenwidth()
    width = int(screen_w * 0.56)
    height = 120
    x = (screen_w - width) // 2
    y = 8
    alpha = 0.92
    try:
        saved = json.loads(STATE.read_text(encoding="utf-8"))
        width = max(340, int(saved.get("width", width)))
        height = max(60, int(saved.get("height", height)))
        x = int(saved.get("x", x))
        y = int(saved.get("y", y))
        alpha = min(1.0, max(0.3, float(saved.get("alpha", alpha))))
    except Exception:
        pass
    root.attributes("-alpha", alpha)
    root.geometry(f"{width}x{height}+{x}+{y}")

    def save_state(*_args):
        try:
            STATE.parent.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps({
                "x": root.winfo_x(), "y": root.winfo_y(),
                "width": root.winfo_width(), "height": root.winfo_height(),
                "alpha": alpha_var.get(),
            }), encoding="utf-8")
        except Exception:
            pass

    bar = tk.Frame(root, bg="#f7f8f9", height=30)
    bar.pack(fill="x", side="top")
    chip = tk.Frame(bar, bg="#d9b24c", width=4, height=18)
    chip.pack(side="left", padx=(10, 8))
    title = tk.Label(bar, text="实时日志", bg="#f7f8f9", fg="#111315",
                     font=("Microsoft YaHei UI", 10, "bold"))
    title.pack(side="left")

    def close(_event=None):
        save_state()
        root.destroy()

    def request_pause():
        try:
            PAUSE_FILE.write_text("pause", encoding="utf-8")
            RESUME_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    def request_resume():
        try:
            RESUME_FILE.write_text("resume", encoding="utf-8")
            PAUSE_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    for text, command, colour in (("暂停", request_pause, "#7c8288"),
                                  ("继续", request_resume, "#2f7d5a")):
        label = tk.Label(bar, text=text, bg="#f7f8f9", fg=colour,
                         font=("Microsoft YaHei UI", 9), cursor="hand2", padx=7)
        label.pack(side="left", padx=(6, 0))
        label.bind("<Button-1>", lambda _e, c=command: c())
        label.bind("<Enter>", lambda _e, w=label: w.configure(bg="#e6ebee"))
        label.bind("<Leave>", lambda _e, w=label: w.configure(bg="#f7f8f9"))

    close_btn = tk.Label(bar, text="×", bg="#f7f8f9", fg="#7c8288",
                         font=("Microsoft YaHei UI", 12), cursor="hand2", padx=8)
    close_btn.pack(side="right", padx=(0, 4))
    close_btn.bind("<Button-1>", close)
    close_btn.bind("<Enter>", lambda _e: close_btn.configure(bg="#c1453b", fg="#ffffff"))
    close_btn.bind("<Leave>", lambda _e: close_btn.configure(bg="#f7f8f9", fg="#7c8288"))

    alpha_var = tk.DoubleVar(value=alpha)
    tk.Label(bar, text="透明度", bg="#f7f8f9", fg="#a0a5aa",
             font=("Microsoft YaHei UI", 9)).pack(side="right", padx=(0, 2))
    tk.Scale(bar, from_=0.3, to=1.0, resolution=0.02, orient="horizontal",
             variable=alpha_var, showvalue=False, length=76, bg="#f7f8f9",
             fg="#7c8288", troughcolor="#e4e6e8", highlightthickness=0, bd=0,
             command=lambda _v: (root.attributes("-alpha", alpha_var.get()), save_state())).pack(side="right")

    tk.Frame(root, bg="#d9b24c", height=2).pack(fill="x", side="top")

    body = tk.Frame(root, bg="#ffffff", padx=8, pady=6)
    body.pack(fill="both", expand=True)
    text = tk.Text(body, bg="#ffffff", fg="#1d2a33", insertbackground="#1d2a33",
                   relief="flat", bd=0, wrap="word", font=("Consolas", 10))
    text.pack(fill="both", expand=True)
    text.configure(state="disabled")
    grip = tk.Label(root, text="◢", bg="#ffffff", fg="#a0a5aa", cursor="bottom_right_corner")
    grip.place(relx=1.0, rely=1.0, anchor="se")

    def drag_start(event):
        root._drag = (event.x_root - root.winfo_x(), event.y_root - root.winfo_y())

    def drag_move(event):
        if getattr(root, "_drag", None):
            root.geometry(f"+{event.x_root - root._drag[0]}+{event.y_root - root._drag[1]}")

    for widget in (bar, title):
        widget.bind("<ButtonPress-1>", drag_start)
        widget.bind("<B1-Motion>", drag_move)
        widget.bind("<ButtonRelease-1>", lambda _e: save_state())

    def grip_start(event):
        root._resize = (event.x_root, event.y_root, root.winfo_width(), root.winfo_height())

    def grip_move(event):
        if getattr(root, "_resize", None):
            x0, y0, w0, h0 = root._resize
            root.geometry(f"{max(340, w0 + event.x_root - x0)}x{max(60, h0 + event.y_root - y0)}")

    grip.bind("<ButtonPress-1>", grip_start)
    grip.bind("<B1-Motion>", grip_move)
    def grip_done(_e):
        root._resize = None
        save_state()
    grip.bind("<ButtonRelease-1>", grip_done)
    root.bind("<Escape>", close)

    user32 = ctypes.windll.user32
    hwnd = int(root.winfo_id())
    parent = user32.GetParent(hwnd)
    if parent:
        hwnd = int(parent)

    gdi32 = ctypes.windll.gdi32

    def round_corners():
        try:
            w, h = root.winfo_width(), root.winfo_height()
            region = gdi32.CreateRoundRectRgn(0, 0, w + 1, h + 1, 14, 14)
            user32.SetWindowRgn(hwnd, region, True)
        except Exception:
            pass
        root.after(800, round_corners)

    def keep_topmost():
        try:
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010)
        except Exception:
            pass
        root.after(1200, keep_topmost)

    round_corners()

    keep_topmost()

    def pump():
        try:
            if LOG.exists():
                with LOG.open("rb") as stream:
                    stream.seek(0, os.SEEK_END)
                    size = stream.tell()
                    stream.seek(max(0, size - 64 * 1024))
                    lines = stream.read().decode("utf-8", "replace").splitlines()[-TAIL_LINES:]
                    body = "\n".join(_collapse_pause_countdown(lines))
                if text.get("1.0", "end-1c") != body:
                    text.configure(state="normal")
                    text.delete("1.0", "end")
                    text.insert("end", body)
                    text.see("end")
                    text.configure(state="disabled")
        except Exception:
            pass
        root.after(500, pump)

    pump()
    root.mainloop()


if __name__ == "__main__":
    main()
