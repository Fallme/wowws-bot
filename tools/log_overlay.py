"""Always-on-top log window in the console's light-gold style.

A frameless Tk window: white body, light-grey title bar with a gold rule,
drag by the bar, resize by the bottom-right grip, opacity slider, close.
It re-asserts HWND_TOPMOST so it stays above a borderless game window.
"""
import ctypes
import os
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "runtime.log"
TAIL_LINES = 400


def main():
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.92)
    root.configure(bg="#ffffff")

    screen_w = root.winfo_screenwidth()
    width = int(screen_w * 0.56)
    height = 120
    root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+8")

    bar = tk.Frame(root, bg="#f5f6f7", height=24)
    bar.pack(fill="x", side="top")
    title = tk.Label(bar, text="实时日志", bg="#f5f6f7", fg="#111315",
                     font=("Microsoft YaHei UI", 9))
    title.pack(side="left", padx=10)

    def close(_event=None):
        root.destroy()

    tk.Button(bar, text="×", command=close, bg="#f5f6f7", fg="#3f444a",
              relief="flat", bd=0, font=("Consolas", 12)).pack(side="right", padx=6)

    alpha_var = tk.DoubleVar(value=0.92)
    tk.Scale(bar, from_=0.3, to=1.0, resolution=0.02, orient="horizontal",
             variable=alpha_var, showvalue=False, length=80, bg="#f5f6f7",
             fg="#7c8288", highlightthickness=0, bd=0,
             command=lambda _v: root.attributes("-alpha", alpha_var.get())).pack(side="right")

    tk.Frame(root, bg="#d9b24c", height=2).pack(fill="x", side="top")

    text = tk.Text(root, bg="#ffffff", fg="#1d2a33", insertbackground="#1d2a33",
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

    def grip_start(event):
        root._resize = (event.x_root, event.y_root, root.winfo_width(), root.winfo_height())

    def grip_move(event):
        if getattr(root, "_resize", None):
            x0, y0, w0, h0 = root._resize
            root.geometry(f"{max(340, w0 + event.x_root - x0)}x{max(60, h0 + event.y_root - y0)}")

    grip.bind("<ButtonPress-1>", grip_start)
    grip.bind("<B1-Motion>", grip_move)
    grip.bind("<ButtonRelease-1>", lambda _e: setattr(root, "_resize", None))
    root.bind("<Escape>", close)

    user32 = ctypes.windll.user32
    hwnd = int(root.winfo_id())
    parent = user32.GetParent(hwnd)
    if parent:
        hwnd = int(parent)

    def keep_topmost():
        try:
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010)
        except Exception:
            pass
        root.after(1200, keep_topmost)

    keep_topmost()

    def pump():
        try:
            if LOG.exists():
                with LOG.open("rb") as stream:
                    stream.seek(0, os.SEEK_END)
                    size = stream.tell()
                    stream.seek(max(0, size - 64 * 1024))
                    body = "\n".join(stream.read().decode("utf-8", "replace").splitlines()[-TAIL_LINES:])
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
