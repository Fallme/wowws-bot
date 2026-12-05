"""Read-only replay: python -m tools.review_voyage <round-directory>."""
import argparse
import json
from pathlib import Path

import cv2

from core.trajectory import TrajectoryRecorder


class Voyage:
    def __init__(self, directory):
        def rows(name):
            with (directory / name).open(encoding="utf-8") as stream:
                return [json.loads(line) for line in stream if line.strip()]
        self.points = [p for p in rows("trajectory.jsonl") if "position" in p]
        self.layers = {r["revision"]: r for r in rows("map_layers.jsonl")}
        if not self.points:
            raise ValueError("这局没有记录到观测帧")

    def frame(self, index):
        point = self.points[index]
        layer = self.layers.get(point["map_revision"], {})
        return TrajectoryRecorder.draw_map(self.points[:index+1], layer.get("islands", []),
                                           layer.get("zones", []), point["epoch"], history_contacts=False,
                                           island_state=layer.get("island_state"))


def main():
    parser = argparse.ArgumentParser(description="逐帧查看航迹、舰首和本帧确认的敌舰；拖动进度条，Q 退出。")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        voyage = Voyage(args.directory)
    except (OSError, ValueError, KeyError) as err:
        parser.exit(1, f"无法读取复盘：{err}\n")
    title = "Voyage review"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    try:
        if len(voyage.points) > 1:
            cv2.createTrackbar("Frame", title, 0, len(voyage.points)-1, lambda _: None)
        last = None
        while cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            index = cv2.getTrackbarPos("Frame", title) if len(voyage.points) > 1 else 0
            if last != index:
                cv2.imshow(title, voyage.frame(index))
                last = index
            if cv2.waitKey(40) & 0xff in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
