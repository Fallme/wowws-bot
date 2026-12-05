"""In-console continuous frame sampler.

Runs beside the bot at >=2 Hz: captures the client area, classifies the scene
and OCRs the speed/autopilot chips. Normal frames stay in a small in-memory
ring and are never written to disk. Only when the caller reports a problem or
a key moment does it dump the recent frames and OCR lines for diagnosis.

A console run can therefore be reviewed afterwards without the process having
written gigabytes of screenshots.
"""
from collections import deque
import json
import os
import threading
import time
from pathlib import Path

import cv2

from core.hud_layout import detect_hud_layout
from core.ocr import RapidOcrBackend
from core.ui import ScreenState

EVIDENCE_ROOT = Path("data") / "ocr_events"
REQUEST_FILE = Path("data") / "ocr_snapshot_request"
REPLY_ROOT = Path("data") / "ocr_snapshots"
RING_SIZE = 24
DUMP_FRAMES = 10


def attach(vision, hwnd, *, interval=0.5):
    """Start one sampler for this vision instance; safe to call twice."""
    if os.environ.get("WOWS_FRAME_MONITOR", "1") == "0":
        return None
    monitor = getattr(vision, "frame_monitor", None)
    if monitor is not None:
        return monitor
    monitor = FrameMonitor(vision, hwnd, interval=interval)
    vision.frame_monitor = monitor
    monitor.start()
    return monitor


def note_event(vision, label, detail="", *, dump=True):
    """Record a diagnosis moment; a no-op when the sampler is not running."""
    monitor = getattr(vision, "frame_monitor", None)
    if monitor is not None:
        monitor.note_event(label, detail, dump=dump)


class FrameMonitor(threading.Thread):
    def __init__(self, vision, hwnd, *, interval=0.5):
        super().__init__(name="frame-monitor", daemon=True)
        self.vision = vision
        self.hwnd = hwnd
        self.interval = max(0.2, float(interval))
        self.ring = deque(maxlen=RING_SIZE)          # (t, half-size BGR)
        self.recent_ocr = deque(maxlen=40)
        self.scene = None
        self.running = threading.Event()
        self.running.set()
        self._backend = None
        self._backend_lock = threading.Lock()
        self._last_event_at = 0.0
        # Capture and OCR are deliberately decoupled: the screenshot cadence
        # stays at ``interval`` (0.5 s is the minimum spacing), while slow OCR
        # always works on the newest frame and never blocks the next capture.
        self._pending = None
        self._pending_lock = threading.Condition()
        self._worker = None

    # -- sampling ---------------------------------------------------------
    def _ocr(self, image, name):
        with self._backend_lock:
            if self._backend is None:
                self._backend = RapidOcrBackend()
            try:
                layout = detect_hud_layout(image)
                crop = layout.crop(image, name)
                if crop is None or crop.size == 0:
                    return []
                tokens = list(self._backend.recognize(crop) or ())
            except Exception:
                return []
        return [(t.text, round(float(t.confidence), 3)) for t in tokens[:6]]

    def run(self):
        self._worker = threading.Thread(target=self._worker_loop,
                                        name="frame-monitor-ocr", daemon=True)
        self._worker.start()
        while self.running.is_set():
            started = time.monotonic()
            try:
                image = self.vision.grab(self.hwnd, allow_stale=True)
            except Exception:
                time.sleep(self.interval)
                continue
            stamp = time.strftime("%H:%M:%S")
            half = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            self.ring.append((stamp, half))
            self._answer_snapshot_request(stamp, half)
            with self._pending_lock:
                self._pending = (stamp, image)
                self._pending_lock.notify()
            time.sleep(max(0.05, self.interval - (time.monotonic() - started)))

    def _worker_loop(self):
        """Classify and OCR the newest frame; skipped frames cost nothing."""
        while self.running.is_set():
            with self._pending_lock:
                self._pending_lock.wait(1.0)
                pending, self._pending = self._pending, None
            if pending is None:
                continue
            stamp, image = pending
            try:
                self.scene = self.vision.classify_screen(image)
            except Exception:
                self.scene = None
            speed = self._ocr(image, "speed")
            autopilot = self._ocr(image, "autopilot")
            self.recent_ocr.append({
                "at": stamp,
                "scene": None if self.scene is None else self.scene.value,
                "speed": speed,
                "autopilot": autopilot,
            })

    def _answer_snapshot_request(self, stamp, half):
        """Write one live frame when an outside observer asks for it."""
        if not REQUEST_FILE.exists():
            return
        try:
            REQUEST_FILE.unlink()
            REPLY_ROOT.mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(REPLY_ROOT / name), half,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            (REPLY_ROOT / "latest.txt").write_text(
                json.dumps({"at": stamp,
                            "scene": None if self.scene is None else self.scene.value,
                            "ocr": list(self.recent_ocr)[-2:]},
                           ensure_ascii=False),
                encoding="utf-8")
        except Exception:
            pass

    # -- evidence ---------------------------------------------------------
    def note_event(self, label, detail="", *, dump=True):
        if not dump or not self.ring:
            return None
        self._last_event_at = time.monotonic()
        base = EVIDENCE_ROOT / (time.strftime("%Y%m%d_%H%M%S") + "_" + str(label))
        base.mkdir(parents=True, exist_ok=True)
        frames = list(self.ring)[-DUMP_FRAMES:]
        names = []
        for index, (stamp, frame) in enumerate(frames):
            name = f"{index:02d}_{stamp.replace(':','')}.jpg"
            cv2.imwrite(str(base / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            names.append(name)
        payload = {
            "label": label,
            "detail": str(detail)[:1000],
            "scene": None if self.scene is None else self.scene.value,
            "frames": names,
            "ocr": list(self.recent_ocr)[-12:],
        }
        (base / "event.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return base

    def stop(self):
        self.running.clear()
