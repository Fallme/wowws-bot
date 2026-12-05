"""Per-round trajectory journal and periodically refreshed map, without game input."""
import json
import logging
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np


class TrajectoryRecorder:
    def __init__(self, directory, *, archive_root=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stream = (self.directory / "trajectory.jsonl").open("a", encoding="utf-8", buffering=1)
        self.layers = (self.directory / "map_layers.jsonl").open("a", encoding="utf-8", buffering=1)
        self.archive_root = archive_root
        self.layer = None
        self.revision = 0
        self.images = {}
        self.image_attempt = None
        self.start_time = None
        self.metadata = {"schema": 2, "coordinates": "normalized; x right, y down; degrees clockwise from map top",
                         "status": "interrupted", "run": self.directory.name}
        self.points = []
        self.islands = []
        self.zones = []
        self.last_render = 0.0
        self.closed = False

    def observe_minimap(self, image, epoch, tick):
        """Keep a visual reference once per viewport, outside the event stream."""
        if self.closed or epoch in self.images or len(self.images) >= 8:
            return
        if self.image_attempt and self.image_attempt[0] == epoch and tick < self.image_attempt[1] + 30:
            return
        self.image_attempt = (epoch, tick)
        try:
            path = self.directory / f"minimap_{epoch:03d}.png"
            ok, data = cv2.imencode(".png", image)
            if ok:
                data.tofile(str(path))
                self.images[epoch] = path.name
        except (cv2.error, OSError):
            logging.getLogger(__name__).warning("小地图快照失败；继续记录坐标", exc_info=True)

    def _map_revision(self, p):
        geometry = p.get("map_geometry")
        if not geometry:
            return None
        layer = dict(geometry=geometry, image=self.images.get(geometry["epoch"]),
                     islands=p.get("minimap_islands") or [], island_state=p.get("island_layer_state"),
                     source=p.get("static_map_source"), zones=p.get("capture_zones") or [])
        if layer != self.layer:
            self.revision += 1
            self.layer = layer
            self.layers.write(json.dumps(dict(revision=self.revision, tick=p.get("tick"), **layer),
                                         ensure_ascii=False) + "\n")
        self.islands, self.zones = layer["islands"], layer["zones"]
        return self.revision

    @staticmethod
    def compass(vector):
        if vector is None or not all(math.isfinite(v) for v in vector) or math.hypot(*vector) < .01:
            return None
        return round(math.degrees(math.atan2(vector[0], -vector[1])) % 360, 1) % 360

    def __call__(self, event):
        if self.closed:
            return
        try:
            if event.topic == "battle.navigation_handoff":
                self.stream.write(json.dumps(dict(time=event.emitted_at, event=event.topic, **event.payload), ensure_ascii=False) + "\n")
                return
            if event.topic == "battle.started":
                self.metadata.update(ship=event.payload.get("ship"), map_span_km=event.payload.get("map_span_km"),
                                     started_at=event.emitted_at)
                return
            if event.topic == "battle.diagnostics_completed":
                self.metadata.update(status="completed", **event.payload)
                return
            if event.topic != "battle.tick":
                return
            payload = event.payload
            revision = self._map_revision(payload)
            at = payload.get("observed_at")
            if at is not None and self.start_time is None:
                self.start_time = at
            position = payload.get("minimap_player")
            valid = bool(position is not None and len(position) == 2
                         and all(math.isfinite(float(v)) and 0 <= float(v) <= 1 for v in position)
                         and not payload.get("player_pose_cached", False))
            record = dict(time=event.emitted_at, tick=payload.get("tick"),
                          position=position if valid else None,
                          mode="native" if payload.get("autopilot_enabled") else payload.get("movement_mode", "qe"),
                          reason=payload.get("movement_reason"), speed_knots=payload.get("speed_knots"),
                          speed_source=payload.get("speed_source"), steering_frame_age_ms=payload.get("steering_frame_age_ms"),
                          drive_power_estimate=payload.get("drive_power_estimate"), drive_seed_source=payload.get("drive_seed_source"),
                          yaw_rate_rad_s=payload.get("yaw_rate_rad_s"),
                          rudder=payload.get("rudder"), throttle=payload.get("throttle"),
                          target=payload.get("navigation_target"), heading=payload.get("minimap_heading"),
                          selected_enemy=payload.get("selected_enemy"),
                          steering_target=payload.get("steering_target"),
                          steering_target_kind=payload.get("steering_target_kind"),
                          secondary_angle_deg=payload.get("secondary_angle_deg"),
                          enemy_bow_angle_deg=payload.get("enemy_bow_angle_deg"),
                          enemy_bearing=payload.get("minimap_target_bearing"))
            geometry = payload.get("map_geometry") or {}
            scan = payload.get("contact_scan", "unavailable")
            record.update(map_revision=revision, epoch=geometry.get("epoch"), contact_scan=scan,
                          elapsed_seconds=round(at-self.start_time, 3) if at is not None else None,
                          enemies=payload.get("minimap_contacts", []) if scan == "observed" else None,
                          enemy_candidate_count=payload.get("enemy_candidate_count"),
                          pose_age_seconds=payload.get("pose_age_seconds"),
                          coast_checked=payload.get("coast_checked"), bow_near_shore=payload.get("bow_near_shore"),
                          stern_water=payload.get("stern_water"), confirmed_cap=payload.get("confirmed_cap"),
                          pose_source=payload.get("pose_source", "fresh" if valid else "missing"),
                          heading_source=payload.get("heading_source", "unknown"),
                          heading_deg=self.compass(record["heading"]), course_deg=self.compass(payload.get("ground_course")))
            self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.points.append(record)
            if event.emitted_at - self.last_render >= 15:
                self.render()
                self.last_render = event.emitted_at
        except Exception:
            logging.getLogger(__name__).exception("轨迹记录失败；继续驾驶")

    @staticmethod
    def connected(previous, current):
        def clock(row):
            return row["time"] if row.get("elapsed_seconds") is None else row["elapsed_seconds"]
        return bool(previous and previous["position"] is not None and current["position"] is not None
                    and previous.get("epoch") == current.get("epoch") and current.get("pose_source") != "reacquired"
                    and 0 < clock(current) - clock(previous) <= 5
                    and math.dist(previous["position"], current["position"]) <= 0.04)

    @classmethod
    def draw_map(cls, points, islands, zones, epoch, *, history_contacts=True, island_state="confirmed"):
        canvas = np.full((850, 800, 3), (35, 30, 20), dtype=np.uint8)
        def pixel(point):
            return tuple(int(30 + float(v) * 740) for v in point)
        for i in range(11):
            n = 30 + i * 74
            cv2.line(canvas, (n, 30), (n, 770), (58, 56, 43), 1)
            cv2.line(canvas, (30, n), (770, n), (58, 56, 43), 1)
        for island in islands:
            polygon = island.get("points", island.get("polygon", [])) if isinstance(island, dict) else island
            if len(polygon) >= 3:
                poly = [np.array([pixel(p) for p in polygon], dtype=np.int32)]
                if island_state == "confirmed":
                    cv2.fillPoly(canvas, poly, (95, 105, 115))
                else:
                    cv2.polylines(canvas, poly, True, (90, 80, 75), 1)
        for zone in zones:
            if zone.get("position") is None:
                continue
            center = pixel(zone["position"])
            cv2.circle(canvas, center, max(2, int(float(zone.get("radius", 0.08)) * 740)), (120, 150, 125), 1)
            cv2.putText(canvas, zone.get("label") or "?", center, cv2.FONT_HERSHEY_SIMPLEX, .5, (210, 220, 210), 1)
        previous = None
        for record in points:
            if record.get("epoch") != epoch:
                previous = None
                continue
            for enemy in (record.get("enemies") or ()) if history_contacts else ():
                cv2.circle(canvas, pixel(enemy["position"]), 2, (80, 90, 175), -1)
            pos = record["position"]
            if pos is not None:
                color = (70, 210, 100) if record["mode"] == "native" else ((90, 100, 250) if "recovery" in str(record["mode"]) else (240, 190, 60))
                if cls.connected(previous, record):
                    cv2.line(canvas, pixel(previous["position"]), pixel(pos), color, 2, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, pixel(pos), 3, color, -1)
                if previous and previous["mode"] != record["mode"]:
                    cv2.circle(canvas, pixel(pos), 5, (255, 255, 255), 1)
            previous = record
        cv2.putText(canvas, "Green: native   Blue: A/D   Red: recovery   White: mode change", (25, 805), cv2.FONT_HERSHEY_SIMPLEX, .52, (225, 225, 225), 1)
        label = f"Samples: {len(points)} | Red dots: enemy sightings | gaps not connected"
        if not history_contacts and points:
            current = points[-1]
            for enemy in current.get("enemies") or ():
                cv2.circle(canvas, pixel(enemy["position"]), 5, (50, 60, 240), -1)
            pos = current["position"]
            if pos is not None:
                cv2.circle(canvas, pixel(pos), 5, (30, 240, 245), -1)
                if current.get("heading_source") == "bow" and current.get("heading"):
                    hx, hy = current["heading"]
                    cv2.arrowedLine(canvas, pixel(pos), pixel((pos[0]+.03*hx, pos[1]+.03*hy)), (30, 240, 245), 2)
            label = (f"t={current.get('elapsed_seconds')}s | pose={current.get('pose_source')} "
                     f"| bow={current.get('heading_deg')} | course={current.get('course_deg')} | scan={current.get('contact_scan')}")
        cv2.putText(canvas, label, (25, 833), cv2.FONT_HERSHEY_SIMPLEX, .5, (180, 180, 180), 1)
        return canvas

    def render(self):
        layer = self.layer or {}
        canvas = self.draw_map(self.points, self.islands, self.zones, layer.get("geometry", {}).get("epoch"),
                               island_state=layer.get("island_state"))
        temporary = self.directory / "trajectory.tmp.png"
        success, data = cv2.imencode(".png", canvas)
        if not success:
            raise OSError("Unable to encode trajectory map")
        data.tofile(str(temporary))
        temporary.replace(self.directory / "trajectory.png")

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.render()
        except Exception:
            logging.getLogger(__name__).exception("轨迹图封存失败")
        finally:
            self.stream.close()
            self.layers.close()
        try:
            self.metadata.update(samples=len(self.points), map_revisions=self.revision)
            (self.directory / "replay.json").write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            if self.archive_root is not None:
                dest = self.archive_root / self.directory.name
                dest.mkdir(parents=True, exist_ok=True)
                for name in ("trajectory.jsonl", "map_layers.jsonl", *self.images.values(), "trajectory.png", "replay.json"):
                    src = self.directory / name
                    if src.is_file():
                        try:
                            os.link(src, dest / name)
                        except OSError:
                            shutil.copy2(src, dest / name)
        except OSError:
            logging.getLogger(__name__).exception("精简复盘归档失败；原局目录保留")
