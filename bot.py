"""Local battle analysis and rule-based orchestration."""

import json
import logging
import math
import os
import shutil
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from core import perf
from core import frame_monitor
from core.events import EventBus, JsonlEventRecorder
from core.trajectory import TrajectoryRecorder
from core.input import create_input_controller
from core.feedback import MovementFeedbackMonitor, SafetyFault
from core.intervention import UserInterventionMonitor
from core.survival import HealthLossTracker
from core.blockage_diagnostics import BlockageTrace
from core.ocr import (
    DistanceOcrService,
    DistanceTrackFilter,
    TargetDistanceReader,
    ViewportTargetTracker,
)
from core.terrain import confirm_terrain, extend_template
from core.torpedo_hud import TorpedoHud, confirm_torpedo_reload, detect_main_gun_selected, detect_torpedo_weapon, inspect_torpedo_hud
from core.live_navigation_guard import read_helm_fix
from core.window import (configured_game_window_size, fit_game_window,
                         get_client_rect, is_fullscreen_window, physical_click)
from core.minimap_geometry import confirm_capture_zones, merge_capture_zones
from core.map_atlas import match_map as match_fixed_map
from strategy.opening_waypoint import select_cap, stern_has_water
from strategy.secondary_course import SecondaryCourse, SecondaryLeg
from core.tracking import MAP_FIX_MAX_GAP, ArrowHeadingFilter, ConsecutivePointFilter, NavigationTargetLock, PoseReacquisition
from core.contact_motion import EnemyMotionEstimator
from core.ui import ScreenState
from core.vision import CaptureZone, PlayerPose, Vision
from strategy.secondary_movement import (
    fallback_contact_allowed,
    MovementMode,
    SecondaryMovementController,
    SecondaryMovementInput,
)
from strategy.trained_helm import TrainedHelm
from strategy.route_planner import CoarseRoutePlanner
from strategy.island_route import IslandRoutePlanner
from strategy.helm_model import HelmModel, MapMotion, YawMotion
from strategy.ship_dynamics import DriveObserver, DriveProfile
from strategy.native_navigation import NativeRouteWatchdog
from strategy.stuck_recovery import StuckRecoveryController

logger = logging.getLogger("bot")
DEFAULT_DEBUG_ROOT = (
    Path("E:/aimemo/docs/screenshots/wows_driving_trials")
)
DEFAULT_KEEP_DEBUG_RUNS = 200
DEFAULT_BLOCKAGE_ROOT = Path("E:/aimemo/docs/screenshots/wows_blockages")
DEFAULT_KEEP_BLOCKAGE_RUNS = 60
DEBUG_MIN_FREE_BYTES = 5 * 1024 ** 3


def debug_retention_limit() -> int:
    try:
        value = int(os.environ.get("WOWS_DEBUG_KEEP_RUNS", DEFAULT_KEEP_DEBUG_RUNS))
    except (TypeError, ValueError):
        return DEFAULT_KEEP_DEBUG_RUNS
    return max(0, value)


def prune_debug_runs(root: Path, keep: int) -> int:
    """Delete the oldest completed run directories beyond a retention cap.

    Each run can hold dozens of full-resolution frames (~50 MB), and an
    unbounded history filled the disk during a live session.  Only directories
    with completed.json are removed; pending or in-progress evidence stays.
    """
    if keep <= 0:
        return 0
    try:
        runs = [
            entry for entry in Path(root).iterdir()
            if entry.is_dir() and entry.name != "pending"
            and (entry / "completed.json").exists()
        ]
    except OSError:
        return 0
    if len(runs) <= keep:
        return 0
    runs.sort(key=lambda entry: entry.stat().st_mtime)
    removed = 0
    for entry in runs[: len(runs) - keep]:
        if (entry / "replay.json").exists() and not (Path(root) / "replays" / entry.name / "replay.json").is_file():
            continue  # Compact archive did not finish; keep its only copy.
        shutil.rmtree(entry, ignore_errors=True)
        removed += 1
    if removed:
        logger.info(
            "诊断截图保留最近 %s 局，已清理最旧 %s 局 (%s)",
            keep, removed, root,
        )
    return removed


def prune_blockage_runs(root: Path, keep: int = DEFAULT_KEEP_BLOCKAGE_RUNS) -> int:
    """Keep only the newest blockage evidence folders; they had no cap before."""
    try:
        entries = [entry for entry in Path(root).iterdir() if entry.is_dir()]
    except OSError:
        return 0
    if len(entries) <= keep:
        return 0
    entries.sort(key=lambda entry: entry.stat().st_mtime)
    removed = 0
    for entry in entries[: len(entries) - keep]:
        shutil.rmtree(entry, ignore_errors=True)
        removed += 1
    if removed:
        logger.info("阻塞诊断证据保留最近 %s 份，已清理最旧 %s 份 (%s)",
                    keep, removed, root)
    return removed


def report_debug_disk_budget(path: Path) -> None:
    try:
        free = shutil.disk_usage(Path(path)).free
    except OSError:
        return
    if free < DEBUG_MIN_FREE_BYTES:
        logger.warning(
            "诊断截图磁盘余量不足: 剩余 %.1fGB (%s)；建议清理旧 run 目录",
            free / 1024 ** 3, path,
        )


@dataclass
class BattleAnalysis:
    image: Any
    width: int
    height: int
    enemies: list[tuple[int, int]] = field(default_factory=list)
    torpedoes_incoming: bool = False
    nearby_enemy_ship_types: set[str] = field(default_factory=set)
    reload_ready: bool = False
    health: float = 1.0
    health_recognized: bool = False
    hud_layout: dict = field(default_factory=dict)
    ended: bool = False
    in_battle: bool = False
    navigation_blocked: bool = False
    bow_near_shore: bool = False
    stern_water: bool = False
    coast_checked: bool = False
    confirmed_cap: bool = False
    secondary_course: SecondaryLeg | None = None
    secondary_route_checked: bool = False
    enemy_source: str = "none"
    visible_target: bool = False
    target_offset_x: float | None = None
    target_viewport_point: tuple[int, int] | None = None
    target_track_id: str | None = None
    target_distance_km: float | None = None
    minimap_distance_km: float | None = None
    distance_source: str = "unknown"
    distance_confidence: float = 0.0
    distance_ocr_raw: str = ""
    minimap_distance: float | None = None
    minimap_target_bearing: float | None = None
    minimap_enemy_count: int = 0
    player_position: tuple[int, int] | None = None
    minimap_player_normalized: tuple[float, float] | None = None
    minimap_heading: tuple[float, float] | None = None
    nearest_enemy_normalized: tuple[float, float] | None = None
    enemy_velocity_normalized: tuple[float, float] | None = None
    enemy_predicted_normalized: tuple[float, float] | None = None
    minimap_contacts: list[dict[str, Any]] = field(default_factory=list)
    contact_scan: str = "unavailable"
    enemy_candidate_count: int | None = None
    pose_age_seconds: float | None = None
    pose_source: str = "missing"
    heading_source: str = "missing"
    ground_course: tuple[float, float] | None = None
    minimap_geometry: dict | None = None
    capture_zones: list[dict[str, Any]] = field(default_factory=list)
    minimap_islands: list[dict[str, Any]] = field(default_factory=list)
    minimap_snapshot: str = ""
    capture_zone_center_normalized: tuple[float, float] | None = None
    capture_zone_radius_normalized: float | None = None
    capture_zone_label: str = ""
    navigation_target_normalized: tuple[float, float] | None = None
    navigation_source: str = "unknown"
    map_center_bearing: float | None = None
    map_center_distance_km: float | None = None
    capture_point_bearing: float | None = None
    capture_point_distance_km: float | None = None
    inside_capture_point: bool = False
    route_phase: str = "unplanned"
    route_progress: float = 0.0
    route_waypoint: int = 0
    route_arrived: bool = False
    island_distance: float | None = None
    island_avoidance_rudder: float | None = None
    kinematic_rudder: float | None = None
    kinematic_avoidance_required: bool = False
    kinematic_all_paths_blocked: bool = False
    kinematic_collision_time_seconds: float | None = None
    kinematic_clearance_km: float | None = None
    kinematic_target: str = ""
    movement_verified: bool = False
    on_fire: bool = False
    flooding: bool = False
    speed_knots: float | None = None
    speed_source: str | None = None
    drive_power_estimate: float | None = None
    drive_seed_source: str | None = None
    frame_observed_at: float | None = None
    steering_frame_age_ms: float | None = None
    autopilot_enabled: bool = False
    autopilot_confirmed: bool = False
    autopilot_hud_visible: bool | None = None
    rudder_indicator: str = "neutral"
    player_pose_cached: bool = False
    fallback_crossed_center: bool = False


@dataclass(frozen=True)
class PendingLaunchReceipt:
    prefire: TorpedoHud
    size: tuple[int, int]
    last_frame_at: float
    deadline: float
    remaining: int = 2


def torpedo_evasion_threat(
    torpedoes_confirmed: bool,
    nearest_enemy_distance_km: float | None,
    nearby_enemy_ship_types,
) -> bool:
    """Allow evasion only for a confirmed nearby torpedo-capable ship."""
    normalized_types = {
        str(value).strip().lower() for value in (nearby_enemy_ship_types or ())
    }
    return bool(
        torpedoes_confirmed
        and nearest_enemy_distance_km is not None
        and nearest_enemy_distance_km <= 10.0
        and {"destroyer", "cruiser"} & normalized_types
    )


def select_forward_navigation_enemy(
    vision,
    pose,
    enemies,
    *,
    max_abs_bearing: float = 0.55,
):
    """Choose a red minimap contact that does not require an about-turn.

    A strictly-nearest selector is unstable after ships pass one another: a
    contact just behind the stern hides every useful contact ahead and makes
    the controller fall back to circling the objective. Keep navigation
    forward-only and mildly prefer contacts close to the current heading.
    """
    candidates = []
    for enemy in enemies or ():
        bearing = float(vision.relative_bearing(pose, enemy))
        if abs(bearing) > max_abs_bearing:
            continue
        distance = math.dist(pose.position, enemy)
        score = distance * (1.0 + 0.35 * abs(bearing))
        candidates.append((score, distance, abs(bearing), enemy, bearing))
    if not candidates:
        return None
    _, distance, _, enemy, bearing = min(
        candidates, key=lambda value: value[:3]
    )
    return enemy, distance, bearing


class BattleBot:
    """Coordinate local visual analysis and deterministic battle rules."""

    def __init__(
        self,
        hwnd,
        ship_config: dict,
        *,
        vision=None,
        gamepad=None,
        distance_reader=None,
    ):
        self.hwnd = hwnd
        self.ship = ship_config
        self.strategy = ship_config.get("strategy", {})
        self.map_span_km = max(10.0, min(100.0, float(self.strategy.get("map_span_km", 50.0))))
        self.map_motion = MapMotion()
        self.yaw_motion = YawMotion()
        self.enemy_motion = EnemyMotionEstimator()
        self.native_route_watchdog = NativeRouteWatchdog()
        self._pursuit_contact_samples = deque(maxlen=3)
        self.helm_model = HelmModel(float(self.strategy.get("qe_rudder_shift_seconds", 15.0)))
        self.qe_speed_knots = max(
            5.0,
            float(
                self.strategy.get(
                    "qe_speed_knots",
                    self.ship.get("navigation", {}).get("speed", 30.0),
                )
            ),
        )
        self.qe_rudder_shift_seconds = max(
            3.0,
            float(self.strategy.get("qe_rudder_shift_seconds", 15.0)),
        )
        self.qe_turning_radius_km = max(
            0.25,
            float(self.strategy.get("qe_turning_radius_km", 1.0)),
        )
        self.drive_profile = DriveProfile.from_navigation(self.ship.get("navigation", {}), self.qe_speed_knots)
        self.drive_observer = DriveObserver()
        self.qe_prediction_horizon_seconds = max(
            30.0,
            float(self.strategy.get("qe_prediction_horizon_seconds", 120.0)),
        )
        self.qe_safety_clearance_km = max(
            0.15,
            float(self.strategy.get("qe_safety_clearance_km", 0.45)),
        )
        self.vision = vision or Vision()
        # Keep the attribute name for compatibility with existing strategy and
        # tests; the default implementation is now native keyboard SendInput.
        self._owns_gamepad = gamepad is None
        self.gamepad = gamepad or create_input_controller(hwnd=hwnd)
        self.helm_model.held_rudder = getattr(self.gamepad, "held_rudder", False) is True
        self._distance_ocr_async = distance_reader is None
        self.distance_reader = distance_reader or TargetDistanceReader(
            minimum_confidence=float(
                self.strategy.get("distance_ocr_min_confidence", 0.78)
            )
        )
        self.distance_ocr_service = (
            DistanceOcrService(self.distance_reader)
            if self._distance_ocr_async
            else None
        )

        self.movement = SecondaryMovementController(
            pursue_enemies=bool(self.strategy.get("pursue_enemies", False)),
            preferred_side=int(self.strategy.get("preferred_side", 1)),
            opening_seconds=float(self.strategy.get("opening_seconds", 55)),
            disengage_health=float(self.strategy.get("disengage_health", 0.28)),
            secondary_enter_distance=float(
                self.strategy.get(
                    "secondary_enter_distance",
                    self.strategy.get("brawl_map_distance", 0.18),
                )
            ),
            ideal_outer_distance=float(
                self.strategy.get("ideal_outer_distance", 0.15)
            ),
            ideal_inner_distance=float(
                self.strategy.get("ideal_inner_distance", 0.10)
            ),
            too_close_distance=float(
                self.strategy.get("too_close_distance", 0.07)
            ),
            island_warning_distance=float(
                self.strategy.get("island_warning_distance", 0.10)
            ),
            island_emergency_distance=float(
                self.strategy.get("island_emergency_distance", 0.055)
            ),
            secondary_range_km=float(
                self.ship.get("secondary", {}).get("range", 11.4)
            ),
            brake_start_km=float(
                self.strategy.get("brake_start_distance_km", 13.0)
            ),
            ideal_outer_km=float(
                self.strategy.get(
                    "ideal_outer_distance_km",
                    self.ship.get("secondary", {}).get("range", 11.4),
                )
            ),
            ideal_inner_km=float(
                self.strategy.get("ideal_inner_distance_km", 7.0)
            ),
            too_close_km=float(
                self.strategy.get("too_close_distance_km", 4.5)
            ),
            capture_throttle=float(
                self.strategy.get("capture_throttle", 0.72)
            ),
            enemy_steering_weight=float(
                self.strategy.get("enemy_steering_weight", 0.84)
            ),
            center_steering_gain=float(
                self.strategy.get("center_steering_gain", 1.35)
            ),
            straight_opening_seconds=float(
                self.strategy.get("straight_opening_seconds", 12.0)
            ),
            secondary_target_km=float(
                self.strategy.get("secondary_target_distance_km", 10.0)
            ),
            secondary_inner_km=float(
                self.strategy.get("secondary_inner_distance_km", 7.0)
            ),
            qe_speed_knots=self.qe_speed_knots,
            qe_rudder_shift_seconds=self.qe_rudder_shift_seconds,
            qe_turning_radius_km=self.qe_turning_radius_km,
        )
        self.stuck_recovery = StuckRecoveryController(
            preferred_side=int(self.strategy.get("preferred_side", 1)),
            stationary_seconds=float(self.strategy.get("stuck_seconds", 18)),
            stationary_pixels=float(
                self.strategy.get("stuck_stationary_pixels", 5.0)
            ),
            low_speed_seconds=float(
                self.strategy.get("stuck_low_speed_seconds", 8.0)
            ),
            low_speed_knots=float(
                self.strategy.get("stuck_low_speed_knots", 1.5)
            ),
            reverse_seconds=float(self.strategy.get("stuck_reverse_seconds", 12.0)),
            cooldown_seconds=float(
                self.strategy.get("stuck_cooldown_seconds", 12.0)
            ),
        )
        self._recovery_waiting_for_pose = False
        self.feedback = MovementFeedbackMonitor(
            timeout_seconds=float(self.strategy.get("feedback_timeout_seconds", 18)),
            missing_timeout_seconds=float(
                self.strategy.get("position_missing_timeout_seconds", 10)
            ),
            movement_pixels=float(
                self.strategy.get("feedback_movement_pixels", 2.0)
            ),
        )
        self.max_movement_feedback_retries = max(
            1, int(self.strategy.get("movement_feedback_retries", 3))
        )
        self.minimap_target_filter = ConsecutivePointFilter(match_radius=18)
        self.navigation_target_lock = NavigationTargetLock()
        self.trained_helm = TrainedHelm(map_span_km=self.map_span_km)
        self.secondary_course = SecondaryCourse()
        self.arrow_heading_filter = ArrowHeadingFilter()
        self.pose_gate = PoseReacquisition()
        self._contact_frame_at = None
        self._map_epoch = 0
        self.route_planner = CoarseRoutePlanner(
            zone_match_ratio=float(
                self.strategy.get("capture_zone_match_ratio", 0.08)
            )
        )
        self.island_route_planner = IslandRoutePlanner()
        self.engagement_route_planner = IslandRoutePlanner()
        self._route_minimap_shape = None
        self._route_minimap_geometry = None
        self.viewport_target_filter = ConsecutivePointFilter(match_radius=90)
        self.viewport_target_tracker = ViewportTargetTracker(match_radius=140)
        self.distance_filter = DistanceTrackFilter(
            stable_samples=int(self.strategy.get("distance_stable_frames", 2)),
            maximum_spread_km=float(
                self.strategy.get("distance_maximum_spread_km", 0.45)
            ),
            stale_seconds=float(
                self.strategy.get("distance_stale_seconds", 1.2)
            ),
        )
        self.smoke_used = False
        self.last_fire = 0.0
        self.last_lock = 0.0
        self.last_torpedo = 0.0
        self._last_torpedo_attempt = 0.0
        self._last_torpedo_release = 0.0
        self._torpedo_restore_pending = False
        self._torpedo_receipt = None
        self._torpedo_restore_attempt_at = float("-inf")
        self._torpedo_trace = None
        self._torpedo_observed_frame = None
        self._reset_torpedo_acquisition()
        self.last_damage_control = 0.0
        self._last_damage_control_attempt = float("-inf")
        self.last_heal = 0.0
        self.heal_used = 0
        self.tick = 0
        self.battle_start_time = 0.0
        self._cached_health = 1.0
        self._health_ocr_valid = False
        self._health_observed_at = float("-inf")
        self._last_health_ocr_attempt_at = float("-inf")
        self._health_loss_tracker = HealthLossTracker()
        self._health_reading_trace = None
        self._pending_health_evidence = deque(maxlen=4)
        self._cached_speed_knots: float | None = None
        self._cached_speed_observed_at = 0.0
        self._last_speed_ocr_attempt_at = float("-inf")
        self._cached_player_pose_normalized: tuple[float, float] | None = None
        self._cached_player_heading: tuple[float, float] | None = None
        self._cached_player_pose_at = 0.0
        self._cached_reload = False
        self._torpedo_samples = deque(maxlen=3)
        self._fire_samples = deque(maxlen=2)
        self._last_fire_anchors = (False, False)
        self._last_fire_status_anchor = False
        self._flood_samples = deque(maxlen=5)
        self._flood_status_samples = deque(maxlen=2)
        self._last_flood_status_anchor = False
        self._autopilot_hud_samples = deque(maxlen=3)
        self._last_route_read_at = float("-inf")
        self._autopilot_hud_absent_since: float | None = None
        self._autopilot_hud_lost_pending = False
        # A single white minimap glyph must never end the native route.  The
        # arrival decision is made only after several physically plausible,
        # fresh player-arrow samples agree that the waypoint was reached.
        self._autopilot_arrival_samples = deque(maxlen=3)
        self._autopilot_zero_speed_since: float | None = None
        self._autopilot_stall_since: float | None = None
        # A stalled native route backs clear before anything else; the game
        # cancels its own autopilot on manual throttle, so the waypoint is
        # re-set after the reverse instead of handing the helm to A/D.
        self._autopilot_reverse_until: float | None = None
        self._autopilot_reverse_sent = False
        # Set on the first control frame after the M-map click.  The game can
        # spend several seconds spawning the ship and rendering its minimap;
        # low speed during that hand-off is not a native-route failure.
        self._native_autopilot_started_at: float | None = None
        # Recent fresh player positions (normalized) for the console trail.
        self._minimap_trail: deque[tuple[float, float] | None] = deque(maxlen=240)
        self._minimap_trail_seen_at = None
        # OCR frame -> dispatched helm latency, sampled for the console log.
        self._command_latency_samples: deque[float] = deque(maxlen=40)
        # Consecutive fresh frames whose bow is inside the shoreline margin.
        # One frame is not enough to hand a healthy native route to A/D.
        self._bow_near_streak = 0
        self._native_spawn_position = None
        # Native-route throttle is reduced to half at most, once per leg.
        self._native_slow = False
        self._shore_hold = self._shore_reverse = False
        self._shore_clear_frames = 0
        self._shore_reverse_attempts = 0
        self._island_samples = deque(maxlen=5)
        self._island_avoidance_until = 0.0
        self._island_avoidance_rudder = 0.0
        self._capture_zone = None
        # Terrain and capture circles do not move during a match.  Freeze the
        # first reliable minimap interpretation and use it as a separate
        # static layer; only ship/contact markers are allowed to update later.
        self._battle_map_islands: list[dict[str, Any]] = []
        self._battle_capture_zones = []
        self._battle_capture_zone_layout: list[dict[str, Any]] = []
        self._static_map_source = ""
        self._map_atlas_match = None
        self._island_layer_candidates = deque(maxlen=5)
        self._zone_layer_candidates = deque(maxlen=5)
        self._unknown_since = None
        self._ended_state_streak = 0
        self._post_battle_grace_seconds = float(
            self.strategy.get("post_battle_grace_seconds", 900.0)
        )
        self.intervention = UserInterventionMonitor(
            hwnd,
            pause_seconds=float(
                self.strategy.get("manual_intervention_pause_seconds", 5.0)
            ),
            latch_seconds=float(
                self.strategy.get("manual_intervention_latch_seconds", 20.0)
            ),
        )
        self.intervention.reset()
        self._bind_automation_observer()
        self.movement_verified = False
        self._last_full_speed_reassert = 0.0
        self._last_applied_rudder = 0.0
        self._rudder_commanded_at = 0.0
        self._rudder_release_until = 0.0
        self._manual_intervention_active = False
        self._manual_intervention_latched = False
        self.opening_autopilot_active = False
        self._native_autopilot_confirmed = False
        self.opening_autopilot_target = ""
        self.opening_autopilot_target_normalized = None
        self.autopilot_retry_pending = False
        self.native_autopilot_abandoned = False
        self._opening_autopilot_attempted = False
        self._tactical_map_attempted_this_battle = False
        self._tactical_map_attempts_used = 0
        self._opening_autopilot_budget_active = False
        self._tactical_map_prefer_message_click = False
        self._opening_autopilot_retry_pending = False
        self._opening_autopilot_pending_target = None
        self._tactical_map_left_open = False
        self._round_control_initialized = False
        self._battle_phase_assumed_active = False
        self._battle_hud_since = None
        self._battle_started_monotonic = None
        self._battle_start_source = None
        self._battle_clock_confirmations = 0
        self._last_battle_clock_seconds = None
        self._last_battle_clock_at = None
        self._last_logged_battle_clock = None
        self._last_logged_battle_clock_at = 0.0
        self._navigation_blocked_since = None
        self._navigation_blocked_released = False
        self.generic_center_route_active = False
        self._fallback_inbound = None
        self._fallback_advance_goal = None
        self.movement_feedback_failures = 0
        self._last_movement_mode = None
        self._last_ocr_at = 0.0
        self._ocr_failures = 0
        self._debug_dir = DEFAULT_DEBUG_ROOT / "pending"
        report_debug_disk_budget(DEFAULT_DEBUG_ROOT)
        self.events = EventBus()
        self._event_recorder = None
        self._round_log_handler: logging.Handler | None = None
        self._round_diagnostics_completed = False
        self.last_analysis: BattleAnalysis | None = None
        self.last_movement_command = None
        self.last_movement_reason = ""
        self.ai = None
        try:
            from core.ai_session import create_session
            self.ai = create_session(self)
        except Exception:
            self.ai = None

    def rebind_window(self, hwnd) -> bool:
        """Bind capture, intervention and native input to a replacement HWND.

        World of Warships can recreate its top-level window while changing
        display mode or recovering from a launcher/login transition.  Keeping
        the old handle makes both OCR and the keyboard focus guard target a
        dead window.  Custom/test controllers are intentionally preserved;
        only the controller owned by this bot is rebuilt.
        """
        new_hwnd = int(hwnd or 0)
        if not new_hwnd:
            return False
        old_hwnd = int(self.hwnd or 0)
        self.hwnd = new_hwnd
        if self._owns_gamepad and new_hwnd != old_hwnd:
            self._release_manual_steering()
            self.gamepad = create_input_controller(hwnd=new_hwnd)
        intervention = getattr(self, "intervention", None)
        if intervention is not None:
            intervention.hwnd = new_hwnd
            intervention.reset()
            self._bind_automation_observer()
        if new_hwnd != old_hwnd:
            self.feedback.reset()
            frame_guard = getattr(getattr(self, "vision", None), "frame_guard", None)
            if frame_guard is not None:
                frame_guard.reset()
            self.movement_verified = False
            logger.info("游戏窗口已重新绑定: %s -> %s", old_hwnd, new_hwnd)
        return True

    def _bind_automation_observer(self) -> None:
        """Drain only this controller's completed native-key transitions."""
        setter = getattr(self.gamepad, "set_automation_observer", None)
        if setter is not None:
            setter(self.intervention.acknowledge_automation)

    def _close_round_diagnostics(self) -> None:
        self._flush_health_transition_evidence()
        recorder = getattr(self, "_trajectory_recorder", None)
        if recorder is not None:
            recorder.close()
            self._trajectory_recorder = None
        if self._event_recorder is not None:
            self._event_recorder.close()
            self._event_recorder = None
        if self._round_log_handler is not None:
            logging.getLogger().removeHandler(self._round_log_handler)
            self._round_log_handler.close()
            self._round_log_handler = None

    def reset(self, *, preserve_movement=False, preserve_static_map=False):
        # ``opening_autopilot_active`` is cleared below, so remember whether a
        # native route owned the telegraph before any state is reset.
        route_was_active = bool(getattr(self, "opening_autopilot_active", False))
        route_was_confirmed = bool(getattr(self, "_native_autopilot_confirmed", False))
        route_was_slow = bool(getattr(self, "_native_slow", False))
        # A stale flag from the previous battle must still be cleared. Only a
        # same-battle reset (which keeps the frozen static map) carries the
        # native route across the boundary.
        keep_route = route_was_active and preserve_static_map
        self._grounding_watchdog = NativeRouteWatchdog()
        now = time.monotonic()
        self._reset_torpedo_acquisition(preserve_budget=preserve_static_map)
        self._close_round_diagnostics()
        self.smoke_used = False
        self.last_fire = now
        self.last_lock = now
        self.last_torpedo = now
        self._last_torpedo_attempt = 0.0
        self._last_torpedo_release = 0.0
        self._torpedo_restore_pending = False
        self._torpedo_receipt = None
        self._torpedo_restore_attempt_at = float("-inf")
        self._torpedo_trace = None
        self._torpedo_observed_frame = None
        damage_control_retry = float(
            self.strategy.get("damage_control_retry_seconds", 3.0)
        )
        other_consumable_cooldown = float(
            self.strategy.get(
                "other_consumable_cooldown_seconds",
                self.strategy.get("heal_cooldown_seconds", 30.0),
            )
        )
        self.last_damage_control = now - damage_control_retry
        self._last_damage_control_attempt = float("-inf")
        self.last_heal = now - other_consumable_cooldown
        self.heal_used = 0
        self.tick = 0
        self.battle_start_time = now
        self.map_motion = MapMotion()
        self.yaw_motion = YawMotion()
        self.enemy_motion = EnemyMotionEstimator()
        self.drive_observer = DriveObserver()
        self.native_route_watchdog = NativeRouteWatchdog()
        self._release_manual_steering()
        self.helm_model = HelmModel(self.qe_rudder_shift_seconds,
                                    held_rudder=getattr(self.gamepad, "held_rudder", False) is True)
        self._pursuit_contact_samples.clear()
        self._native_contact_last = None
        self._cached_health = 1.0
        self._health_ocr_valid = False
        self._health_observed_at = float("-inf")
        self._last_health_ocr_attempt_at = float("-inf")
        self._health_loss_tracker.reset()
        self._health_reading_trace = None
        self._pending_health_evidence = deque(maxlen=4)
        self._cached_speed_knots = None
        self._cached_speed_observed_at = 0.0
        self._last_speed_ocr_attempt_at = float("-inf")
        self._cached_player_pose_normalized = None
        self._cached_player_heading = None
        self._cached_player_pose_at = 0.0
        self._cached_reload = False
        self._torpedo_samples.clear()
        self._fire_samples.clear()
        self._last_fire_status_anchor = False
        self._flood_samples.clear()
        self._flood_status_samples.clear()
        self._last_flood_status_anchor = False
        self._clear_route_loss()
        self._autopilot_arrival_samples.clear()
        self._autopilot_zero_speed_since = None
        self._autopilot_stall_since = None
        self._autopilot_reverse_until = None
        self._autopilot_reverse_sent = False
        self._native_autopilot_started_at = None
        self._native_spawn_position = None
        self._native_slow = False
        self._fallback_inbound = None
        self._fallback_advance_goal = None
        self._island_samples.clear()
        self._shore_hold = self._shore_reverse = False
        self._shore_clear_frames = 0
        self._shore_reverse_attempts = 0
        self._island_avoidance_until = 0.0
        self._island_avoidance_rudder = 0.0
        self._capture_zone = None
        self._unknown_since = None
        self._battle_phase_assumed_active = False
        self._battle_phase_unconfirmed_since = None
        self._battle_phase_preparing_since = None
        self._battle_phase_escape_attempts = 0
        self._battle_hud_since = None
        self._battle_started_monotonic = None
        self._battle_start_source = None
        self._battle_clock_confirmations = 0
        self._last_battle_clock_seconds = None
        self._last_battle_clock_at = None
        self._last_logged_battle_clock = None
        self._last_logged_battle_clock_at = 0.0
        self._navigation_blocked_since = None
        self._navigation_blocked_released = False
        self._ended_state_streak = 0
        self.movement_verified = False
        self._last_full_speed_reassert = 0.0
        self._last_applied_rudder = 0.0
        self._rudder_commanded_at = 0.0
        self._rudder_release_until = 0.0
        self._manual_intervention_active = False
        self._manual_intervention_latched = False
        self.autopilot_retry_pending = False
        self.native_autopilot_abandoned = False
        # A fresh new battle clears the previous match's geometry. When M-map
        # autopilot was already configured during the loading/HUD hand-off, or
        # when the same battle is merely being resumed, keep the static layer
        # captured from that battle's tactical map.
        if not preserve_static_map:
            self._battle_map_islands = []
            self._battle_capture_zones = []
            self._battle_capture_zone_layout = []
            self._static_map_source = ""
            self._map_atlas_match = None
            self._island_layer_candidates.clear()
            self._zone_layer_candidates.clear()
            # This is a fresh battle, even when the lifecycle first sees it
            # directly on the HUD (for example after Continue Battle from the
            # results page).  Do not carry the previous match's bounded M-map
            # attempt into the new one.  Preconfigured opening autopilot keeps
            # ``preserve_static_map=True`` and therefore retains this guard for
            # the same battle.
            self._tactical_map_attempted_this_battle = False
            self._tactical_map_attempts_used = 0
            self._opening_autopilot_budget_active = False
            self._tactical_map_prefer_message_click = False
            self._opening_autopilot_retry_pending = False
            self._opening_autopilot_pending_target = None
            self._minimap_trail.clear()
            self._bow_near_streak = 0
        elif self._battle_capture_zone_layout:
            # Pixel coordinates belong to the previous framebuffer crop.
            # Re-materialize them from the frozen normalized layout so a
            # same-battle resume also survives a resolution/UI-scale change.
            self._battle_capture_zones = []
        self.opening_autopilot_active = False
        self._native_autopilot_confirmed = False
        self._native_slow = False
        if keep_route:
            # A mid-route reset must not demote the game's autopilot into the
            # closed-loop path; that would send A/D and cancel the route.
            self.opening_autopilot_active = True
            self._native_autopilot_confirmed = route_was_confirmed
            self._native_slow = route_was_slow
        self.opening_autopilot_target = ""
        self.opening_autopilot_target_normalized = None
        self._tactical_map_left_open = False
        self.generic_center_route_active = False
        self.movement_feedback_failures = 0
        self._last_movement_mode = None
        self._last_ocr_at = 0.0
        self._ocr_failures = 0
        self._debug_dir = DEFAULT_DEBUG_ROOT / (time.strftime("run_%Y%m%d_%H%M%S_") + str(time.time_ns()))
        self.events = EventBus()
        self._event_recorder = JsonlEventRecorder(self._debug_dir / "events.jsonl")
        self.events.subscribe(self._event_recorder)
        self._trajectory_recorder = TrajectoryRecorder(self._debug_dir, archive_root=DEFAULT_DEBUG_ROOT / "replays")
        self.events.subscribe(self._trajectory_recorder)
        self._round_log_handler = logging.FileHandler(
            self._debug_dir / "round.log",
            encoding="utf-8",
        )
        self._round_log_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
            )
        )
        logging.getLogger().addHandler(self._round_log_handler)
        self._round_diagnostics_completed = False
        self.events.publish(
            "battle.started",
            ship=self.ship.get("name", "unknown"),
            map_span_km=self.map_span_km,
            secondary_range_km=self.ship.get("secondary", {}).get("range"),
        )
        self.last_analysis = None
        self.last_movement_command = None
        self.last_movement_reason = ""
        self.movement.reset()
        self.stuck_recovery.reset()
        self._recovery_waiting_for_pose = False
        self.feedback.reset()
        self.minimap_target_filter.reset()
        self.navigation_target_lock.reset()
        self.trained_helm.reset()
        self.secondary_course.reset()
        self.arrow_heading_filter.reset()
        self.pose_gate = PoseReacquisition()
        self._contact_frame_at = None
        self.route_planner.reset()
        self.island_route_planner.reset()
        self.engagement_route_planner.reset()
        self._route_minimap_shape = None
        self._route_minimap_geometry = None
        self.viewport_target_filter.reset()
        self.viewport_target_tracker.reset()
        self.distance_filter.reset()
        # Do not clear a real keyboard pause at a lifecycle boundary. The
        # monitor is seeded in __init__ and injected input is filtered by the
        # controller's timestamp; reset here used to erase intervention that
        # arrived while a new battle was being recognized.
        if self._distance_ocr_async:
            self.rebuild_distance_ocr()
        if not preserve_movement:
            # Never drop an active native route to STOP: during the opener the
            # telegraph must stay at FULL (the user rule: at least 1/2).
            if keep_route:
                release = getattr(self.gamepad, "release_steering", None)
                if release is not None:
                    release()
            else:
                self.gamepad.stop()

    def rebuild_distance_ocr(self):
        """Replace the async OCR service after its executor was shut down.

        ``collect_battle_rewards`` closes the service while a settlement page
        may still turn out to be unconfirmed.  When the battle then continues
        on a later loop the combat code re-enters without ``reset()``, so the
        service must be rebuilt here or ``executor.submit`` raises on a
        shutdown pool and aborts the whole run.
        """
        if self.distance_ocr_service is not None:
            self.distance_ocr_service.close()
            self.distance_ocr_service = DistanceOcrService(self.distance_reader)

    @staticmethod
    def _island_layer_signature(islands) -> tuple:
        shapes = []
        for island in islands or ():
            points = island.get("points", ()) if isinstance(island, dict) else ()
            if len(points) < 3:
                continue
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            shapes.append(
                (
                    round(sum(xs) / len(xs) / 0.035),
                    round(sum(ys) / len(ys) / 0.035),
                    round((max(xs) - min(xs)) / 0.04),
                    round((max(ys) - min(ys)) / 0.04),
                )
            )
        return tuple(sorted(shapes))

    @staticmethod
    def _confirmed_island_layer(samples, items, *, required=3):
        """Confirm coastline pixels independently across recent observations."""
        return confirm_terrain(samples, items, required)

    @staticmethod
    def _zone_layer_signature(zones, minimap_shape) -> tuple:
        height, width = minimap_shape[:2]
        scale = max(min(height, width), 1)
        return tuple(
            sorted(
                (
                    str(getattr(zone, "label", "") or "").upper(),
                    round((zone.center[0] / max(width, 1)) / 0.025),
                    round((zone.center[1] / max(height, 1)) / 0.025),
                    round((float(zone.radius) / scale) / 0.02),
                )
                for zone in (zones or ())
            )
        )

    @staticmethod
    def _confirmed_static_layer(samples, signature, items, *, required=3):
        if not items or not signature:
            samples.clear()
            return None
        samples.append((signature, list(items)))
        if len(samples) < required:
            return None
        recent = list(samples)[-required:]
        if all(sample_signature == signature for sample_signature, _ in recent):
            return recent[-1][1]
        return None

    @staticmethod
    def _normalized_capture_zone_layout(zones, map_shape) -> list[dict[str, Any]]:
        height, width = map_shape[:2]
        scale = max(min(height, width), 1)
        return [
            {
                "label": str(getattr(zone, "label", "") or ""),
                "state": str(getattr(zone, "state", "unknown") or "unknown"),
                "position": (
                    float(zone.center[0]) / max(width, 1),
                    float(zone.center[1]) / max(height, 1),
                ),
                "radius": float(zone.radius) / scale,
            }
            for zone in (zones or ())
        ]

    def _capture_zones_for_shape(self, map_shape):
        """Materialize frozen normalized point geometry in a live minimap."""
        height, width = map_shape[:2]
        scale = max(min(height, width), 1)
        return [
            CaptureZone(
                center=(
                    int(round(float(item["position"][0]) * width)),
                    int(round(float(item["position"][1]) * height)),
                ),
                radius=float(item["radius"]) * scale,
                label=str(item.get("label", "")),
                state=str(item.get("state", "unknown")),
            )
            for item in self._battle_capture_zone_layout
        ]

    def begin_tactical_map_static_capture(self) -> None:
        """Start a fresh per-battle static-map sampling window.

        This is intentionally separate from the first captured frame.  The M
        key may have opened the overlay while OCR/capture is still settling;
        clearing here prevents a failed first sample from leaking the previous
        battle's map into the new one.
        """
        self._battle_map_islands = []
        self._battle_capture_zones = []
        self._battle_capture_zone_layout = []
        self._static_map_source = ""
        self._map_atlas_match = None
        self._island_layer_candidates.clear()
        self._zone_layer_candidates.clear()

    def _synchronize_minimap_geometry(self, shape):
        """Invalidate pixel/normalized evidence when the map viewport changes."""
        bounds = getattr(self.vision, "minimap_bounds", None)
        geometry = (tuple(shape[:2]), tuple(bounds) if bounds is not None else None,
                    getattr(self.vision, "minimap_bounds_source", None))
        previous = self._route_minimap_geometry
        self._route_minimap_geometry = geometry
        self._route_minimap_shape = tuple(shape[:2])
        if previous is None or previous[:2] == geometry[:2]:
            # Same viewport rectangle: a bounds-source label change does not
            # move pixels, so the frozen terrain and route stay valid.
            return
        self._map_epoch += 1
        self._minimap_trail.clear()
        self._minimap_trail_seen_at = None
        self.pose_gate = PoseReacquisition()
        self._contact_frame_at = None
        logger.info("小地图 UI 边界变化: %s -> %s；重新确认地图与玩家位置", previous, geometry)
        self.trained_helm.reset()
        self.begin_tactical_map_static_capture()
        self.route_planner.reset()
        self.island_route_planner.reset()
        self.engagement_route_planner.reset()
        self.minimap_target_filter.reset()
        self.navigation_target_lock.reset()
        self.secondary_course.reset()
        self.arrow_heading_filter.reset()
        self.map_motion = MapMotion()
        self.yaw_motion = YawMotion()
        self.enemy_motion.reset()
        self._cached_player_pose_normalized = None
        self._cached_player_heading = None
        self._cached_player_pose_at = 0.0
        self._capture_zone = None
        self._island_samples.clear()
        self._island_avoidance_until = 0.0
        self._island_avoidance_rudder = 0.0
        self._native_spawn_position = None
        self.native_route_watchdog = NativeRouteWatchdog()

    def capture_tactical_map_static_layer(self, image, *, begin=False) -> bool:
        """Sample immutable terrain and point geometry from the open M map.

        Five tactical-map frames are sampled; a coastline seen in at least
        three is frozen. Once frozen, the battle loop never re-segments these
        shapes from the noisy small minimap; only player/enemy markers remain
        live.
        """
        if begin:
            self.begin_tactical_map_static_capture()
        if self._battle_map_islands and self._battle_capture_zone_layout:
            return True
        tactical_finder = getattr(self.vision, "find_tactical_map", None)
        tactical_map = tactical_finder(image) if tactical_finder is not None else None
        if tactical_map is None or tactical_map.size == 0:
            return False

        # Terrain icons are intentionally read from the clear bottom-right
        # minimap while M is open. The translucent full-screen tactical plane
        # exposes the 3D scene underneath and merges snowy islands with the
        # ocean; its large capture circles, however, are excellent point
        # geometry. Both sources describe the same normalized 10x10 grid.
        minimap_finder = getattr(self.vision, "find_minimap", None)
        static_minimap = (
            minimap_finder(image) if minimap_finder is not None else None
        )
        terrain_map = (
            static_minimap
            if static_minimap is not None and static_minimap.size > 0
            else tactical_map
        )

        if not self._battle_map_islands:
            island_finder = getattr(
                self.vision,
                "find_minimap_island_outlines",
                None,
            )
            islands = island_finder(terrain_map) if island_finder is not None else []
            confirmed_islands = self._confirmed_island_layer(
                self._island_layer_candidates,
                islands,
            )
            if confirmed_islands:
                self._battle_map_islands = list(confirmed_islands)

        if not self._battle_capture_zone_layout:
            pose_finder = getattr(
                self.vision,
                "find_player_pose_on_minimap",
                None,
            )
            pose = pose_finder(tactical_map) if pose_finder is not None else None
            player = None if pose is None else pose.position
            zone_finder = getattr(self.vision, "find_capture_zones", None)
            zone_backend = getattr(
                getattr(self.distance_reader, "backend", None),
                "recognize",
                None,
            )
            zone_backend = (
                getattr(self.distance_reader, "backend", None)
                if zone_backend is not None
                else None
            )
            if zone_finder:
                try:
                    zones = zone_finder(
                        tactical_map,
                        player=player,
                        ocr_backend=zone_backend,
                    )
                except TypeError:
                    # Keep compatibility with small test/custom vision
                    # adapters that still expose the two-argument method.
                    zones = zone_finder(tactical_map, player=player)
            else:
                zones = []
            if getattr(self, "_zone_vote_view", None) != "tactical":
                self._zone_layer_candidates.clear()
                self._zone_vote_view = "tactical"
            confirmed_zones = confirm_capture_zones(
                self._zone_layer_candidates, zones, tactical_map.shape,
            )
            if confirmed_zones:
                self._battle_capture_zone_layout = self._normalized_capture_zone_layout(
                    confirmed_zones,
                    tactical_map.shape,
                )

        before = len(self._battle_map_islands)
        self._battle_map_islands = self._strip_capture_rings(
            self._battle_map_islands, self._battle_capture_zone_layout,
        )
        if len(self._battle_map_islands) != before:
            logger.info(
                "剔除 %s 个被误识别为岛屿的占领圈轮廓",
                before - len(self._battle_map_islands),
            )
        self._try_match_map_atlas()
        complete = bool(
            self._battle_map_islands and self._battle_capture_zone_layout
        )
        if complete and self._static_map_source != "tactical_map":
            self._static_map_source = "tactical_map"
            logger.info(
                "M大地图静态层已锁定：山体 %s 个、占领点 %s 个；本局不再更新几何",
                len(self._battle_map_islands),
                len(self._battle_capture_zone_layout),
            )
        return complete

    @staticmethod
    def _refresh_zone_states(fixed_zones, observed_zones):
        """Keep fixed point geometry while allowing ownership colour to update."""
        refreshed = []
        for fixed in fixed_zones:
            compatible = [
                candidate
                for candidate in observed_zones
                if (
                    not getattr(fixed, "label", "")
                    or not getattr(candidate, "label", "")
                    or str(candidate.label).upper() == str(fixed.label).upper()
                )
                and math.dist(candidate.center, fixed.center)
                <= max(float(fixed.radius) * 0.35, 12.0)
            ]
            if compatible:
                nearest = min(
                    compatible,
                    key=lambda candidate: math.dist(candidate.center, fixed.center),
                )
                refreshed.append(
                    replace(fixed, state=getattr(nearest, "state", "unknown"))
                )
            else:
                refreshed.append(fixed)
        return refreshed

    def enable_opening_autopilot(
        self,
        target: str,
        *,
        target_normalized: tuple[float, float] | None = None,
    ):
        self._release_manual_steering()
        self.native_route_watchdog.reset()
        self._pursuit_contact_samples.clear()
        self._native_contact_last = None
        self._native_slow = False
        self.opening_autopilot_active = True
        self._native_half_attempts = 0
        self._native_half_at = float("-inf")
        self._native_autopilot_confirmed = False
        self.generic_center_route_active = False
        self.opening_autopilot_target = str(target or "地图中心")
        self.opening_autopilot_target_normalized = target_normalized
        self.autopilot_retry_pending = False
        self.native_autopilot_abandoned = False
        self._clear_route_loss()
        self._autopilot_arrival_samples.clear()
        self._autopilot_zero_speed_since = None
        self._autopilot_stall_since = None
        self._autopilot_reverse_until = None
        self._autopilot_reverse_sent = False
        self._shore_hold = self._shore_reverse = False
        self._shore_reverse_attempts = 0
        self._bow_near_streak = 0
        # Let the first control tick start the coastline grace clock with the
        # caller's own time base instead of mixing in the wall clock.
        self._native_autopilot_started_at = None
        self.last_movement_command = None
        self.last_movement_reason = (
            f"游戏自动航行已设定至{self.opening_autopilot_target}"
        )
        self._last_movement_mode = "autopilot_route"

    def complete_round_diagnostics(
        self,
        round_number: int,
        *,
        outcome: str = "unknown",
    ) -> Path:
        """Finalize this round; retain evidence for every completed or interrupted round."""
        if self._round_diagnostics_completed:
            return self._debug_dir
        self.events.publish(
            "battle.diagnostics_completed",
            round_number=int(round_number),
            outcome=str(outcome or "unknown"),
            final_tick=self.tick,
        )
        logger.info(
            "第 %s 局诊断证据已封存: %s",
            round_number,
            self._debug_dir,
        )
        self._close_round_diagnostics()
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        (self._debug_dir / "completed.json").write_text(
            json.dumps(
                {
                    "round_number": int(round_number),
                    "outcome": str(outcome or "unknown"),
                    "final_tick": int(self.tick),
                    "completed_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self._round_diagnostics_completed = True
        prune_debug_runs(self._debug_dir.parent, debug_retention_limit())
        prune_blockage_runs(DEFAULT_BLOCKAGE_ROOT)
        report_debug_disk_budget(self._debug_dir.parent)
        return self._debug_dir

    def enable_generic_center_route(self, reason: str = ""):
        """Establish real control ownership once, for arrival and setup failure."""
        if self.opening_autopilot_active and not self.native_autopilot_abandoned:
            self._resynchronize_forward_controls()
        self.native_autopilot_abandoned = True
        self.native_route_watchdog.reset()
        self.opening_autopilot_active = False
        self._native_autopilot_confirmed = False
        self.opening_autopilot_target_normalized = None
        self._autopilot_arrival_samples.clear()
        self._autopilot_zero_speed_since = None
        self._autopilot_stall_since = None
        self._autopilot_hud_absent_since = None
        self._autopilot_hud_lost_pending = False
        self._native_autopilot_started_at = None
        if not self.generic_center_route_active:
            self.movement.reset()
            self.trained_helm.reset()
            self.navigation_target_lock.reset()
            self.engagement_route_planner.reset()
        self.generic_center_route_active = True
        self._last_movement_mode = None
        self.last_movement_reason = reason or "通用驾驶接管，驶向地图中央"

    def request_autopilot_retry(self, reason: str = "", *, synchronize_forward=True):
        """Hand a lost native route to generic minimap steering."""
        if self.native_autopilot_abandoned and not self.opening_autopilot_active:
            return
        self.native_route_watchdog.reset()
        # A stalled native route owns the game's real rudder and telegraph
        # independently of our caches. Cancel it with a deterministic
        # forward/neutral hand-off before generic A/D resumes; otherwise a
        # stale green HUD can be rediscovered and lock the bot at zero speed.
        if synchronize_forward:
            self._resynchronize_forward_controls()
        self.opening_autopilot_active = False
        self._native_autopilot_confirmed = False
        self.generic_center_route_active = False
        self._autopilot_zero_speed_since = None
        self._autopilot_stall_since = None
        self._autopilot_hud_absent_since = None
        self._autopilot_hud_lost_pending = False
        self.autopilot_retry_pending = True
        # The game's green route indicator can remain visible after a manual
        # forward/neutral takeover.  Never let that stale HUD re-arm native
        # autopilot in the same match, or A/D becomes locked again on every
        # other frame while the ship remains pressed against terrain.
        self.native_autopilot_abandoned = True
        self.last_movement_command = None
        self._last_movement_mode = "autopilot_retry"
        self.last_movement_reason = (
            reason
            or "原生自动航行失效，准备切换小地图闭环驾驶；不再打开M地图"
        )
        self.events.publish("battle.navigation_handoff", tick=self.tick, reason=self.last_movement_reason)
        frame_monitor.note_event(self.vision, "autopilot_handoff", self.last_movement_reason)
        logger.info("[驾驶接管] %s", self.last_movement_reason)

    def _apply_map_center_objective(self, analysis: BattleAnalysis):
        analysis.capture_point_bearing = analysis.map_center_bearing
        analysis.capture_point_distance_km = analysis.map_center_distance_km
        arrival_distance = float(
            self.strategy.get("capture_arrival_distance_km", 4.5)
        )
        arrived = bool(
            analysis.map_center_distance_km is not None
            and analysis.map_center_distance_km <= arrival_distance
        )
        analysis.inside_capture_point = arrived
        analysis.route_phase = "station" if arrived else "transit"
        analysis.route_progress = 1.0 if arrived else analysis.route_progress
        analysis.route_waypoint = 2 if arrived else 0
        analysis.route_arrived = arrived
        analysis.navigation_target_normalized = (0.5, 0.5)
        analysis.navigation_source = "minimap_center"

    def _apply_nearest_capture_objective(self, analysis: BattleAnalysis) -> bool:
        """Send the closed-loop fallback to a real objective, not the map edge.

        The old generic route advanced across the map along the spawn axis,
        which could point at open water past the last capture point. Prefer
        the nearest red/white point, then any point, and only fall back to the
        centre when no point layout is known.
        """
        zones = [zone for zone in self._battle_capture_zone_layout
                 if zone.get("position") is not None]
        position = analysis.minimap_player_normalized
        if not zones or position is None:
            return False
        def preference(zone):
            friendly = 1 if zone.get("state") == "friendly" else 0
            return (friendly, math.dist(position, zone["position"]))
        zone = min(zones, key=preference)
        center = tuple(zone["position"])
        radius = max(.02, float(zone.get("radius", .05)))
        distance = math.dist(position, center)
        analysis.navigation_target_normalized = center
        analysis.navigation_source = "capture_zone_objective"
        analysis.capture_zone_center_normalized = center
        analysis.capture_zone_radius_normalized = radius
        analysis.capture_zone_label = str(zone.get("label", ""))
        analysis.capture_point_distance_km = distance * self.map_span_km
        heading = analysis.minimap_heading
        if heading is not None:
            dx, dy = center[0] - position[0], center[1] - position[1]
            analysis.capture_point_bearing = math.atan2(
                heading[0] * dy - heading[1] * dx,
                heading[0] * dx + heading[1] * dy,
            ) / math.pi
        inside = distance <= radius * .96
        analysis.inside_capture_point = inside
        analysis.route_phase = "station" if inside else "transit"
        analysis.route_arrived = inside
        analysis.route_progress = 1.0 if inside else analysis.route_progress
        return True

    def _apply_generic_objective(self, analysis: BattleAnalysis):
        """Go inward, then keep advancing across mid-map instead of orbiting."""
        if self._apply_nearest_capture_objective(analysis):
            return
        self._apply_map_center_objective(analysis)
        position, heading = analysis.minimap_player_normalized, analysis.minimap_heading
        if analysis.player_pose_cached or position is None or heading is None:
            return
        if self._fallback_inbound is None:
            anchor = self._native_spawn_position or position
            inward = (.5 - anchor[0], .5 - anchor[1])
            length = math.hypot(*inward)
            if length < .10 and self._native_spawn_position is None:
                inward = heading
                length = math.hypot(*inward)
            if length > 1e-6:
                self._fallback_inbound = (inward[0] / length, inward[1] / length)
        if (self._fallback_advance_goal is None and self._fallback_inbound is not None
                and analysis.map_center_distance_km is not None
                and analysis.map_center_distance_km <= 5.0):
            self._fallback_advance_goal = tuple(.5 + .24 * axis for axis in self._fallback_inbound)
        goal = self._fallback_advance_goal
        if goal is None:
            return
        dx, dy = goal[0] - position[0], goal[1] - position[1]
        distance = math.hypot(dx, dy) * self.map_span_km
        # Once beyond the forward goal's plane, do not U-turn to hit it exactly.
        hx, hy = self._fallback_inbound
        passed = dx * hx + dy * hy <= 0.0
        ahead = not (passed or distance <= 3.0)
        analysis.fallback_crossed_center = True
        analysis.inside_capture_point = not ahead
        analysis.navigation_target_normalized = goal
        analysis.navigation_source = "minimap_forward_push"
        analysis.capture_point_distance_km = distance if ahead else None
        analysis.capture_point_bearing = (
            math.atan2(heading[0] * dy - heading[1] * dx,
                       heading[0] * dx + heading[1] * dy) / math.pi if ahead else 0.0
        )
        analysis.route_phase = "transit" if ahead else "station"
        analysis.route_arrived = not ahead

    def _minimap_pixels_to_km(self, minimap, pixel_distance):
        return self.vision.minimap_pixels_to_km(minimap, pixel_distance) * self.map_span_km / 50.0

    @staticmethod
    def _strip_capture_rings(islands, zones):
        """Drop a coastline candidate that is really a capture-zone ring.

        Snow maps draw the zone as a large pale disc; the terrain detector can
        mistake its outer edge for an island roughly the size of the zone.
        Real islands inside a zone are much smaller and are kept.
        """
        kept = []
        for item in islands or ():
            points = item.get("points") or []
            if len(points) < 3:
                kept.append(item)
                continue
            cx = sum(point[0] for point in points) / len(points)
            cy = sum(point[1] for point in points) / len(points)
            radius = max(math.hypot(point[0] - cx, point[1] - cy)
                         for point in points)
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            width = max(xs) - min(xs)
            height = max(ys) - min(ys)
            # A very large, near-square contour is the zone disc even when no
            # capture zone has been recognised yet.
            ring = bool(
                radius >= 0.12 and width > 0 and height > 0
                and max(width, height) / max(min(width, height), 1e-6) <= 1.25
            )
            for zone in zones:
                center = zone.get("position")
                zone_radius = float(zone.get("radius") or 0.0)
                if center is None or zone_radius <= 0:
                    continue
                if (math.dist((cx, cy), tuple(center)) <= zone_radius * 1.08
                        and abs(radius - zone_radius) <= zone_radius * 0.35):
                    ring = True
                    break
            if not ring:
                kept.append(item)
        return kept

    def _try_match_map_atlas(self):
        """Adopt the fixed coastline layer once enough islands agree."""
        if self._map_atlas_match is not None:
            return
        if len(self._battle_map_islands) < 6:
            return
        try:
            match = match_fixed_map(self._battle_map_islands)
        except Exception:
            logger.debug("固定地图匹配失败；继续使用本局 OCR 岸线", exc_info=True)
            return
        if match is None:
            return
        self._map_atlas_match = match.name
        self._battle_map_islands = [dict(item) for item in match.islands]
        self._static_map_source = f"atlas:{match.key}"
        logger.info(
            "地图匹配成功: %s（相似度 %.0f%%），采用固定岸线 %s 个；"
            "占领点仍按本局实时识别",
            match.name, match.score * 100, len(match.islands),
        )

    def _trained_helm_command(self, analysis: BattleAnalysis, now: float):
        """Use the minimap-trained planner for normal closed-loop driving."""
        if self.opening_autopilot_active or not self.generic_center_route_active:
            return None
        if analysis.player_pose_cached or analysis.torpedoes_incoming:
            return None
        if (analysis.kinematic_avoidance_required or analysis.navigation_blocked
                or analysis.secondary_course is not None or analysis.inside_capture_point):
            return None
        islands = self._battle_map_islands or analysis.minimap_islands
        goal = analysis.navigation_target_normalized
        if not islands or len(islands) < 3 or goal is None:
            return None
        self._sync_manual_helm()
        speed = self.map_motion.fresh_speed(now)
        if speed is None:
            speed = self.qe_speed_knots * 1.852 / 3600 * float(self.strategy.get("qe_speed_scale", 5.22))
        coast_angle = self.helm_model.coast_angle(
            now, speed, self.qe_turning_radius_km, self.yaw_motion.fresh_rate(now),
            float(self.strategy.get("qe_yaw_response_seconds", 4.0)),
        )
        return self.trained_helm.plan(
            position=analysis.minimap_player_normalized,
            heading=analysis.minimap_heading,
            goal=goal,
            islands=islands,
            now=now,
            coast_angle=coast_angle,
            pixel_span=min(self._route_minimap_shape) if self._route_minimap_shape else None,
        )

    def _kinematic_target_normalized(
        self, analysis: BattleAnalysis
    ) -> tuple[tuple[float, float] | None, str]:
        """Choose an engagement goal; hold course only while closing range."""
        objective = analysis.navigation_target_normalized
        if analysis.secondary_course is not None:
            return analysis.secondary_course.point, analysis.secondary_course.phase
        if analysis.navigation_source == "minimap_island_waypoint":
            return objective, "绕岛航点"
        if analysis.confirmed_cap:
            return objective, "占领点"
        enemy = (None if analysis.secondary_route_checked or self.strategy.get("pursue_enemies",False)
                 else analysis.nearest_enemy_normalized)
        enemy_bearing = analysis.minimap_target_bearing
        if self.generic_center_route_active and not fallback_contact_allowed(
            enemy_bearing, analysis.map_center_bearing, analysis.map_center_distance_km,
            crossed_center=analysis.fallback_crossed_center,
        ):
            enemy = None
        range_km = float(self.ship.get("secondary", {}).get("range", 11.4))
        # A forward projection is only a holding course while it closes range.
        # Once the enemy lies abeam/astern, that projection becomes a retreat.
        closing_enemy = False
        if enemy is not None and analysis.minimap_player_normalized is not None and analysis.minimap_heading is not None:
            px, py = analysis.minimap_player_normalized
            hx, hy = analysis.minimap_heading
            dx, dy = enemy[0] - px, enemy[1] - py
            magnitude = math.hypot(dx, dy) * math.hypot(hx, hy)
            closing_enemy = magnitude > 0 and (dx*hx + dy*hy) / magnitude >= .5
        if (analysis.minimap_player_normalized is not None
                and analysis.minimap_heading is not None
                and ((enemy is not None and closing_enemy and analysis.minimap_distance_km is not None
                      and analysis.minimap_distance_km <= range_km * .85)
                     or (enemy is None and (analysis.inside_capture_point
                         or (self.generic_center_route_active and not analysis.fallback_crossed_center
                             and analysis.map_center_distance_km is not None
                             and analysis.map_center_distance_km <= 5.0))))):
            # Once in range, chasing the exact enemy/point centre continually
            # demands a U-turn. Project ahead and let yaw damping/terrain own
            # steering while the slower telegraph preserves engagement time.
            x, y = analysis.minimap_player_normalized
            hx, hy = analysis.minimap_heading
            length = math.hypot(hx, hy)
            if length > .01:
                step_km = 5.0 if self.generic_center_route_active and enemy is None else 2.0
                step = step_km / max(self.map_span_km, 1.0)
                projected = (max(.02, min(.98, x + hx/length*step)),
                             max(.02, min(.98, y + hy/length*step)))
                # Even a forward-facing course must not overshoot a very
                # close ship or leave the actual capture zone.
                if enemy is not None and math.dist(projected, enemy) < math.dist((x, y), enemy):
                    return projected, "接战稳舵"
                if (enemy is None and self.generic_center_route_active
                        and (analysis.inside_capture_point or (
                            not analysis.fallback_crossed_center and analysis.map_center_distance_km is not None
                            and analysis.map_center_distance_km <= 5.0))):
                    return projected, "中央水域稳舵搜索"
                if (enemy is None and analysis.capture_zone_center_normalized is not None
                        and analysis.capture_zone_radius_normalized is not None
                        and math.dist(projected, analysis.capture_zone_center_normalized)
                        <= analysis.capture_zone_radius_normalized * .85):
                    return projected, "点内稳舵"
        enemy_allowed = bool(
            enemy is not None
            and enemy_bearing is not None
            and abs(enemy_bearing) <= 0.50
            and (
                analysis.inside_capture_point
                or analysis.capture_point_bearing is None
                or abs(analysis.capture_point_bearing) <= 0.28
            )
        )
        if not enemy_allowed:
            return objective, "中央点"
        if objective is None:
            return enemy, "前方敌舰"
        enemy_weight = min(
            0.90,
            float(self.strategy.get("enemy_steering_weight", 0.84))
            + (0.06 if analysis.inside_capture_point else 0.0),
        )
        return (
            (
                objective[0] * (1.0 - enemy_weight)
                + enemy[0] * enemy_weight,
                objective[1] * (1.0 - enemy_weight)
                + enemy[1] * enemy_weight,
            ),
            "前方敌舰",
        )

    def _reassert_full_speed(self):
        reassert = getattr(self.gamepad, "reassert_full_speed", None)
        if reassert is not None:
            reassert()
            return
        full_speed = getattr(self.gamepad, "full_speed", None)
        if full_speed is not None:
            full_speed()

    def _release_manual_steering(self):
        release = getattr(self.gamepad, "release_steering", None)
        if callable(release):
            release()
            self._sync_manual_helm()

    def _drive_seed(self, now, map_speed):
        """Prefer a recent HUD speed at a crawl, where map pixels quantize."""
        unit = max(.1, float(self.strategy.get("qe_speed_scale", 5.22))) * 1.852 / 3600
        vmax = self.qe_speed_knots * unit
        source = None
        if map_speed is not None and math.isfinite(map_speed) and 0 <= map_speed <= vmax * 1.35:
            source = "minimap"
        else:
            map_speed = None
        hud = self._cached_speed_knots
        if (hud is not None and math.isfinite(hud) and 0 <= now - self._cached_speed_observed_at <= 4
                and abs(hud) <= self.qe_speed_knots * 1.35
                and (map_speed is None or map_speed < 5 * unit)):
            map_speed, source = max(0., hud) * unit, "hud"
        dispatch = getattr(self.gamepad, "last_dispatch", None)
        notch = getattr(dispatch, "throttle_notch", None)
        gear = notch / 4 if isinstance(notch, int) and 0 <= notch <= 4 else None
        retention = 1 - abs(self.helm_model.actual) * (
            1 - float(self.strategy.get("qe_turn_speed_retention", .76 if self.ship.get("type") == "BB" else .8)))
        power = self.drive_observer.sample(self.drive_profile, now,
                                           map_speed / vmax if map_speed is not None else None, gear, retention)
        # Unknown speed at takeover: check clearance at full speed; do not log it as measured.
        return (vmax if map_speed is None else map_speed), power, source or "unobserved_upper_bound"

    def _sync_manual_helm(self):
        state = getattr(self.gamepad, "steering_state", None)
        if self.helm_model.held_rudder and callable(state):
            order, changed_at = state()
            if order != self.helm_model.order:
                self.helm_model.command(order, changed_at)
                self._last_applied_rudder = order
                self._rudder_commanded_at = changed_at
            return order
        return None

    def _resynchronize_forward_controls(self):
        """Take deterministic forward/neutral-rudder ownership from the game."""
        resynchronize = getattr(
            self.gamepad,
            "resynchronize_forward_controls",
            None,
        )
        if resynchronize is not None:
            resynchronize()
            self._record_applied_helm(0.0, time.monotonic())
            return
        takeover = getattr(self.gamepad, "takeover_from_autopilot", None)
        if takeover is not None:
            takeover()
            self._record_applied_helm(0.0, time.monotonic())
            return
        self._reassert_full_speed()

    def _record_applied_helm(self, rudder, now):
        """Commit recovery/handoff orders only after the device accepted them."""
        self.helm_model.command(rudder, now)
        if self._last_applied_rudder != self.helm_model.order:
            self._rudder_commanded_at = now
        self._last_applied_rudder = self.helm_model.order
        self._rudder_release_until = 0.0

    def _movement_feedback_update(self, now, position, throttle):
        """Retry feedback faults locally before escalating to human takeover."""
        try:
            feedback = self.feedback.update(now, position, throttle)
        except SafetyFault as error:
            # The white player arrow can disappear for a few captures while
            # the tactical overlay fades, an island label overlaps it, or a
            # frame arrives mid-transition.  That is a vision gap, not proof
            # that the ship stopped.  Keep the last safe straight/full-speed
            # command and wait for the next minimap frame; crucially, do not
            # turn without a current minimap pose and never end a whole round
            # just because one detector is temporarily unavailable.
            if "无法识别玩家小地图位置" in str(error):
                self.feedback.reset()
                self.movement_verified = False
                self.enable_generic_center_route(
                    "小地图暂未定位舰船，保持当前安全航向与全速，等待实时小地图恢复"
                )
                self._reassert_full_speed()
                logger.warning(
                    "[SYSTEM] 小地图暂未定位白箭头；保持当前航向，不打舵，等待下一帧识别"
                )
                return None
            self.movement_feedback_failures += 1
            if self.movement_feedback_failures > self.max_movement_feedback_retries:
                raise SafetyFault(
                    "通用航行连续反馈失败，重试后仍无法确认舰船移动: "
                    f"{error}"
                ) from error
            self.feedback.reset()
            self.movement_verified = False
            self.enable_generic_center_route(
                "航行反馈失败，通用驾驶向地图中央接管；"
                f"正在重试 {self.movement_feedback_failures}/"
                f"{self.max_movement_feedback_retries}"
            )
            self._reassert_full_speed()
            logger.warning(
                "[SYSTEM] 航行反馈失败 (%s/%s): %s；重新识别并向地图中央接管",
                self.movement_feedback_failures,
                self.max_movement_feedback_retries,
                error,
            )
            return None
        self.movement_verified = feedback.verified
        if feedback.verified:
            self.movement_feedback_failures = 0
        return feedback

    def _latency_compensated_rudder(
        self,
        desired: float,
        now: float,
        *,
        safety_override: bool = False,
    ) -> float:
        """Debounce ordinary reversals without delaying verified avoidance."""
        desired = max(-1.0, min(float(desired), 1.0))

        def direction(value):
            return 0 if abs(value) < 0.10 else (1 if value > 0 else -1)

        current_direction = direction(self._last_applied_rudder)
        desired_direction = direction(desired)
        hold_seconds = float(
            self.strategy.get("rudder_minimum_hold_seconds", 1.1)
        )
        if now < self._rudder_release_until and not safety_override:
            return 0.0
        changing_direction = desired_direction != current_direction
        if (
            changing_direction
            and current_direction
            and desired_direction
            and not safety_override
            and self._rudder_commanded_at > 0
            and now - self._rudder_commanded_at < hold_seconds
        ):
            return self._last_applied_rudder
        # Debounce ordinary course corrections. Confirmed collision avoidance
        # can counter-order immediately; physical rudder slew remains modeled.
        if (
            current_direction
            and desired_direction
            and desired_direction != current_direction
            and not safety_override
        ):
            self._last_applied_rudder = 0.0
            self._rudder_commanded_at = 0.0
            self._rudder_release_until = now + 0.65
            return 0.0
        if changing_direction:
            self._rudder_commanded_at = now
        self._last_applied_rudder = desired
        return desired

    def _clear_route_loss(self):
        self._autopilot_hud_samples.clear()
        self._autopilot_hud_absent_since = None
        self._autopilot_hud_lost_pending = False
        self._last_route_read_at = float("-inf")

    def _observe_route_indicator(self, visible, observed_at):
        # Only consecutive observations in one uninterrupted live segment
        # count. Unreadable text is never evidence for a change of helm.
        gap = observed_at - self._last_route_read_at
        if visible is not False or not 0 < gap <= 12.0:
            self._clear_route_loss()
        self._last_route_read_at = observed_at
        if visible is True and not self._native_autopilot_confirmed:
            self._native_autopilot_confirmed = True
            logger.info("[SYSTEM] 左下角已识别自动驾驶开启，原生航线确认成功")
        if (visible is not False or not self._native_autopilot_confirmed
                or self.native_autopilot_abandoned):
            return
        if self._autopilot_hud_absent_since is None:
            self._autopilot_hud_absent_since = observed_at
        self._autopilot_hud_samples.append(False)
        if (len(self._autopilot_hud_samples) >= 3
                and observed_at - self._autopilot_hud_absent_since >= 6.0):
            self._autopilot_hud_lost_pending = True

    @perf.timed("战斗分析", slow_ms=500)
    def analyze(self) -> BattleAnalysis:
        flush_health_evidence = getattr(self, "_flush_health_transition_evidence", None)
        if callable(flush_health_evidence):
            flush_health_evidence()
        observed_at = time.monotonic()
        try:
            # A stationary ship or tactical-map transition can legitimately
            # produce identical frames. Movement feedback, not frame novelty,
            # is the authoritative safety check during battle.
            image = self.vision.grab(self.hwnd, allow_stale=True)
        except TypeError:
            # Lightweight fixture/custom vision implementations may expose the
            # older one-argument interface.
            image = self.vision.grab(self.hwnd)
        height, width = image.shape[:2]
        analysis = BattleAnalysis(image=image, width=width, height=height, frame_observed_at=observed_at)
        if getattr(getattr(self.vision, "last_frame_quality", None), "reason", None) == "capture_stale":
            # A frozen HUD is not another enemy fix, death vote or permission
            # to move. The existing unknown-frame grace handles recovery.
            self._contact_frame_at = None
            self._ended_state_streak = 0
            self.secondary_course.reset()
            self.viewport_target_tracker.reset()
            self.distance_filter.reset()
            analysis.contact_scan = "capture_stale"
            return analysis
        classifier = getattr(self, "runtime_screen_classifier", None)
        state = (classifier or self.vision.classify_screen)(image)
        # While a battle controller is active, the broad port detector is not
        # authoritative. A live HUD can resemble the port carousel when the
        # minimap/consumables are dense. Require a positive result surface to
        # end the battle so a false PORT frame can never launch ship selection.
        if classifier is None and state == ScreenState.PORT:
            battle_hud_detector = getattr(self.vision, "_has_battle_hud", None)
            if callable(battle_hud_detector) and battle_hud_detector(image):
                state = ScreenState.BATTLE
        raw_ended = state == ScreenState.RESULTS
        if raw_ended:
            self._ended_state_streak += 1
        else:
            self._ended_state_streak = 0
        # A single result/port-shaped frame can be a transition animation or
        # a broad colour match.  End combat only after the lifecycle evidence
        # is stable on two consecutive captures; until then the existing
        # throttle/rudder telegraph is left untouched.
        analysis.ended = self._ended_state_streak >= 2
        analysis.in_battle = state == ScreenState.BATTLE
        analysis.secondary_route_checked = bool(self.strategy.get("pursue_enemies", False))
        layout_reader = getattr(self.vision, "hud_layout", None)
        if analysis.in_battle and callable(layout_reader):
            try:
                analysis.hud_layout = layout_reader(image).diagnostics()
            except Exception:
                logger.debug("HUD 布局诊断暂不可用", exc_info=True)

        if not analysis.in_battle:
            self._clear_route_loss()
            self._contact_frame_at = None
            self.pose_gate.samples.clear()
            self.arrow_heading_filter.miss()
            self._health_loss_tracker.reset()
            self._island_samples.clear()
            self.viewport_target_tracker.reset()
            self.distance_filter.reset()
        if analysis.ended:
            return analysis

        health = None
        health_reader = getattr(self.vision, "read_health_fraction", None)
        health_due = (
            analysis.in_battle and health_reader is not None
            and observed_at - self._last_health_ocr_attempt_at >= (
                3.0 if self._health_ocr_valid and self._cached_health <= 0.0 else 1.0
            )
        )
        if health_due:
            self._last_health_ocr_attempt_at = observed_at
            try:
                health = health_reader(
                    image,
                    getattr(self.distance_reader, "backend", None),
                )
            except Exception:
                logger.debug("生命值 OCR 本帧不可用", exc_info=True)
        # Health is calculated exclusively from the numeric ``current/max``
        # readout.  Never estimate it from the padded colour bar: on this HUD a
        # visually full bar occupies only about 88.8% of the old crop.
        if health is not None and (
            not math.isfinite(float(health)) or not 0.0 <= float(health) <= 1.0
        ):
            health = None
        if health_due:
            self._health_loss_tracker.observe(health, observed_at)
        if health is not None:
            health = max(0.0, min(float(health), 1.0))
            if self._health_ocr_valid and abs(health - self._cached_health) >= .08:
                self._record_health_transition(
                    image, health, observed_at, analysis.hud_layout, defer=True,
                )
            self._cached_health = health
            self._health_ocr_valid = True
            self._health_observed_at = observed_at
        analysis.health = self._cached_health
        analysis.health_recognized = self._health_ocr_valid and (
            self._cached_health <= 0.0
            or observed_at - self._health_observed_at <= 8.0
        )
        if analysis.health_recognized and analysis.health <= 0.0:
            # Spectator frames retain battle anchors but have no speed dial.
            # Continue checking the scene and periodically re-read numeric HP.
            self._clear_route_loss()
            self.native_route_watchdog.reset()
            self._autopilot_stall_since = None
            self._cached_speed_knots = None
            self._last_speed_ocr_attempt_at = float("-inf")
            return analysis

        if analysis.in_battle:
            # Route/rudder are control facts, not broad green-pixel guesses.
            # The old masks confused consumables and decoration for E rudder
            # and then cancelled otherwise valid native routes.
            analysis.autopilot_enabled = bool(self.opening_autopilot_active)
            if self.opening_autopilot_active:
                text_reader = getattr(
                    self.vision,
                    "read_autopilot_enabled_text",
                    None,
                )
                backend = getattr(self.distance_reader, "backend", None)
                if text_reader is not None and observed_at - self._last_route_read_at >= 2.0:
                    hud_visible = text_reader(image, backend)
                    analysis.autopilot_hud_visible = hud_visible
                    self._observe_route_indicator(hud_visible, observed_at)
            analysis.autopilot_confirmed = bool(
                self.opening_autopilot_active
                and self._native_autopilot_confirmed
            )
            minimap = self.vision.find_minimap(image)
            minimap_enemies = []
            minimap_zones = []
            island_sample = None
            if minimap is None:
                self._contact_frame_at = None
                self.pose_gate.samples.clear()
                self.arrow_heading_filter.miss()
            if minimap is not None:
                self._synchronize_minimap_geometry(minimap.shape)
                shape, bounds, source = self._route_minimap_geometry
                analysis.minimap_geometry = dict(epoch=self._map_epoch, shape=shape, bounds=bounds, source=source)
                recorder = getattr(self, "_trajectory_recorder", None)
                if recorder is not None:
                    recorder.observe_minimap(minimap, self._map_epoch, self.tick)
                if self._contact_frame_at is None or not 0 <= observed_at - self._contact_frame_at <= MAP_FIX_MAX_GAP:
                    self.minimap_target_filter.reset()
                self._contact_frame_at = observed_at
                analysis.contact_scan = "observed"
                minimap_enemies, torpedoes_seen = (
                    self.vision.analyze_minimap(minimap)
                )
                analysis.enemy_candidate_count = len(minimap_enemies)
                island_outline_finder = getattr(
                    self.vision, "find_minimap_island_outlines", None
                )
                if (island_outline_finder is not None
                        and self._map_atlas_match is None and (
                    not self._battle_map_islands or self._navigation_blocked_released
                    or (self.tick > 0 and self.tick % 15 == 0)
                )):
                    detected_islands = island_outline_finder(minimap)
                    confirmed_islands = self._confirmed_island_layer(
                        self._island_layer_candidates,
                        detected_islands,
                    )
                    if confirmed_islands:
                        first_template = not self._battle_map_islands
                        self._battle_map_islands = list(confirmed_islands if
                            self._navigation_blocked_released and getattr(self.vision, "minimap_bounds_source", None) == "grid"
                            else extend_template(self._battle_map_islands, confirmed_islands))
                        if not self._static_map_source:
                            self._static_map_source = "minimap_fallback"
                        if first_template:
                            logger.info(
                                "小地图逐像素多帧确认山体: %s 个轮廓；后续低频补全",
                                len(self._battle_map_islands),
                            )
                        self._battle_map_islands = self._strip_capture_rings(
                            self._battle_map_islands,
                            self._battle_capture_zone_layout,
                        )
                        self._try_match_map_atlas()
                else:
                    detected_islands = []
                # Show the current coastline immediately in the control panel;
                # only the separately confirmed static layer is allowed to
                # influence route planning.
                analysis.minimap_islands = list(
                    self._battle_map_islands or detected_islands
                )
                if len(minimap_enemies) > 16:
                    analysis.contact_scan = "rejected_noise"
                    logger.warning(
                        "拒绝异常小地图检测: %s 个敌舰候选", len(minimap_enemies)
                    )
                    minimap_enemies = []
                # The confirmed static layout still identifies cap labels when
                # their circle is temporarily obscured in the current frame.
                minimap_enemies = [point for point in minimap_enemies if not any(
                    math.dist((point[0] / max(minimap.shape[1], 1),
                               point[1] / max(minimap.shape[0], 1)), zone["position"]) <= .024
                    for zone in self._battle_capture_zone_layout
                )]
                minimap_enemies = self.minimap_target_filter.update(minimap_enemies)
                # The minimap contains large yellow capture/range overlays that
                # are visually indistinguishable from the old broad torpedo
                # mask. False positives here caused an immediate hard turn away
                # from the capture point. Keep this emergency override disabled
                # until a local, player-relative torpedo detector is available.
                self._torpedo_samples.append(bool(torpedoes_seen))
                analysis.minimap_enemy_count = len(minimap_enemies)
                pose = self.vision.find_player_pose_on_minimap(minimap)
                if pose is not None:
                    candidate_normalized = (
                        pose.position[0] / max(minimap.shape[1], 1),
                        pose.position[1] / max(minimap.shape[0], 1),
                    )
                    # Capture points, range labels and ship status glyphs can
                    # all contain a small filled white triangle.  Reject a
                    # candidate that would require the ship to teleport across
                    # the minimap.  At 30 knots the real per-frame displacement
                    # is tiny; this deliberately generous bound still permits
                    # delayed frames and short capture gaps.
                    analysis.pose_source = self.pose_gate.update(
                        candidate_normalized, observed_at, self._cached_player_pose_normalized,
                        self._cached_player_pose_at, min(minimap.shape[:2]), self.map_span_km,
                        max(.12, self.qe_speed_knots * 1.852/3600 * float(self.strategy.get("qe_speed_scale", 5.22)) * 1.6))
                    if analysis.pose_source in ("fresh", "reacquired"):
                        if analysis.pose_source == "reacquired":
                            self.arrow_heading_filter.reset()
                            self.map_motion = MapMotion()
                            self.yaw_motion = YawMotion()
                            self.enemy_motion.reset()
                        self._cached_player_pose_normalized = candidate_normalized
                        self._cached_player_heading = tuple(pose.heading)
                        self._cached_player_pose_at = observed_at
                    else:
                        logger.debug(
                            "拒绝小地图玩家箭头瞬移候选: previous=%s candidate=%s",
                            self._cached_player_pose_normalized,
                            candidate_normalized,
                        )
                        pose = None
                elif (
                    self._cached_player_pose_normalized is not None
                    and self._cached_player_heading is not None
                    and observed_at - self._cached_player_pose_at <= 2.5
                ):
                    pose = PlayerPose(
                        position=(
                            int(round(self._cached_player_pose_normalized[0] * minimap.shape[1])),
                            int(round(self._cached_player_pose_normalized[1] * minimap.shape[0])),
                        ),
                        heading=self._cached_player_heading,
                    )
                    analysis.player_pose_cached = True
                    analysis.pose_source = "cached"
                if pose is None or analysis.player_pose_cached:
                    self.arrow_heading_filter.miss()
                    if analysis.pose_source != "rejected_jump":
                        self.pose_gate.samples.clear()
                player = None if pose is None else pose.position
                if self._cached_player_pose_normalized is not None:
                    analysis.pose_age_seconds = round(max(0., observed_at - self._cached_player_pose_at), 3)
                analysis.player_position = player
                if self._recovery_waiting_for_pose and not analysis.player_pose_cached:
                    self.route_planner.replan()
                if pose is not None:
                    analysis.minimap_player_normalized = (
                        player[0] / max(minimap.shape[1], 1),
                        player[1] / max(minimap.shape[0], 1),
                    )
                    # Steering follows the white minimap arrow itself.  Ship
                    # displacement is not a heading sensor: during a broad
                    # turn it lags the bow and can make the controller add
                    # more rudder in the wrong direction.
                    if not analysis.player_pose_cached:
                        position = analysis.minimap_player_normalized
                        # Keep the battle's real path for the console radar;
                        # only fresh samples, and only after visible movement,
                        # so a jittering arrow does not thicken the line.
                        self._observe_console_trail(position, observed_at, analysis.pose_source)
                        self.map_motion.observe(analysis.minimap_player_normalized, observed_at, self.map_span_km,
                                                pixel_span=min(minimap.shape[:2]))
                        analysis.ground_course = self.map_motion.fresh_course(observed_at)
                    course_heading = (self.arrow_heading_filter.heading if analysis.player_pose_cached
                                      else self.arrow_heading_filter.update(pose.heading))
                    analysis.heading_source = ("cached" if analysis.player_pose_cached else
                                               "held_flip" if self.arrow_heading_filter.pending else "bow")
                    navigation_pose = (
                        pose
                        if course_heading is None
                        else replace(pose, heading=course_heading)
                    )
                    analysis.minimap_heading = tuple(navigation_pose.heading)
                    if analysis.heading_source == "bow":
                        self.yaw_motion.observe(navigation_pose.heading, observed_at)
                    map_center = (
                        minimap.shape[1] / 2.0,
                        minimap.shape[0] / 2.0,
                    )
                    center_pixels = math.dist(player, map_center)
                    analysis.map_center_distance_km = (
                        self._minimap_pixels_to_km(
                            minimap, center_pixels
                        )
                    )
                    analysis.map_center_bearing = self.vision.relative_bearing(
                        navigation_pose, map_center
                    )
                    # Static geometry comes from the five-frame M-map sample.
                    # Convert its normalized positions into the current small
                    # minimap once, then keep them fixed for the whole match.
                    if (
                        self._battle_capture_zone_layout
                        and not self._battle_capture_zones
                    ):
                        self._battle_capture_zones = self._capture_zones_for_shape(
                            minimap.shape
                        )
                    # Revisit the map in five-frame bursts. A partial opening
                    # observation is useful but is not a complete objective list.
                    if self._battle_capture_zones and self.tick % 20 >= 5:
                        minimap_zones = list(self._battle_capture_zones)
                        display_zones = list(self._battle_capture_zones)
                    else:
                        if (getattr(self, "_zone_vote_view", None) != "minimap"
                                or (self._battle_capture_zones and self.tick % 20 == 0)):
                            self._zone_layer_candidates.clear()
                        self._zone_vote_view = "minimap"
                        zone_finder = getattr(
                            self.vision,
                            "find_capture_zones",
                            None,
                        )
                        if zone_finder is not None:
                            zone_backend = getattr(
                                getattr(self.distance_reader, "backend", None),
                                "recognize",
                                None,
                            )
                            zone_backend = (
                                getattr(self.distance_reader, "backend", None)
                                if zone_backend is not None
                                else None
                            )
                            try:
                                detected_zones = zone_finder(
                                    minimap,
                                    player=player,
                                    ocr_backend=zone_backend,
                                )
                            except TypeError:
                                detected_zones = zone_finder(
                                    minimap,
                                    player=player,
                                )
                        else:
                            detected_zones = []
                        display_zones = list(self._battle_capture_zones)
                        if detected_zones:
                            confirmed_zones = confirm_capture_zones(
                                self._zone_layer_candidates, detected_zones, minimap.shape,
                            )
                            if confirmed_zones:
                                prior_count = len(self._battle_capture_zones)
                                self._battle_capture_zones = merge_capture_zones(
                                    self._battle_capture_zones, confirmed_zones, minimap.shape)
                                self._battle_capture_zone_layout = (
                                    self._normalized_capture_zone_layout(
                                        self._battle_capture_zones,
                                        minimap.shape,
                                    )
                                )
                                if not self._static_map_source:
                                    self._static_map_source = "minimap_fallback"
                                if len(self._battle_capture_zones) > prior_count:
                                    logger.info("小地图多帧确认占领点：%d → %d", prior_count, len(self._battle_capture_zones))
                            minimap_zones = list(self._battle_capture_zones)
                            # Single-frame candidates can be displayed as
                            # provisional, but never enter the navigation list.
                            display_zones = list(minimap_zones) + [
                                z for z in detected_zones if not any(
                                    math.dist(z.center, known.center) < .55 * known.radius
                                    or (z.label and z.label == known.label) for known in minimap_zones)]
                        else:
                            confirm_capture_zones(self._zone_layer_candidates, [], minimap.shape)
                            minimap_zones = list(self._battle_capture_zones)
                            display_zones = list(self._battle_capture_zones)
                    analysis.capture_zones = [
                        {
                            "label": zone.label,
                            "confirmed": zone in minimap_zones,
                            "state": getattr(zone, "state", "unknown"),
                            "position": [
                                zone.center[0] / max(minimap.shape[1], 1),
                                zone.center[1] / max(minimap.shape[0], 1),
                            ],
                            "radius": zone.radius
                            / max(min(minimap.shape[:2]), 1),
                        }
                        for zone in display_zones
                    ]
                    select_zone = getattr(
                        self.vision,
                        "select_navigation_capture_zone",
                        None,
                    )
                    if select_zone is not None:
                        detected_zone = select_zone(minimap_zones, player)
                    else:
                        find_nearest = getattr(
                            self.vision, "find_nearest_capture_zone", None
                        )
                        detected_zone = (
                            find_nearest(minimap, player)
                            if find_nearest is not None
                            else self.vision.find_central_capture_zone(minimap)
                        )
                    if (self._native_spawn_position is None and not analysis.player_pose_cached
                            and max(abs(v-.5) for v in analysis.minimap_player_normalized) >= .12):
                        self._native_spawn_position = analysis.minimap_player_normalized
                    preferred = select_cap(self._battle_capture_zone_layout,
                        analysis.minimap_player_normalized,
                        self._native_spawn_position or analysis.minimap_player_normalized)
                    if preferred and minimap_zones:
                        detected_zone = min(minimap_zones, key=lambda z: math.dist(
                            (z.center[0]/minimap.shape[1], z.center[1]/minimap.shape[0]), preferred["position"]))
                    if detected_zone is not None:
                        self.route_planner.observe_zone(
                            detected_zone,
                            minimap.shape,
                            # The point geometry is frozen for this match.
                            # Ownership can change visually, but must not make
                            # the route jump between circles every frame.
                            allow_retarget=bool(preferred and math.dist(
                                analysis.minimap_player_normalized, preferred["position"]) <= .96*preferred["radius"]),
                        )
                    self._capture_zone = self.route_planner.zone
                    if self._capture_zone is not None:
                        analysis.capture_zone_center_normalized = (
                            self._capture_zone.center[0]
                            / max(minimap.shape[1], 1),
                            self._capture_zone.center[1]
                            / max(minimap.shape[0], 1),
                        )
                        analysis.capture_zone_radius_normalized = (
                            self._capture_zone.radius
                            / max(min(minimap.shape[:2]), 1)
                        )
                        analysis.capture_zone_label = getattr(
                            self._capture_zone, "label", ""
                        )
                        analysis.confirmed_cap = any(math.dist(z["position"],
                            analysis.capture_zone_center_normalized) < .02 for z in self._battle_capture_zone_layout)
                        capture_pixels = math.dist(
                            player, self._capture_zone.center
                        )
                        analysis.capture_point_distance_km = (
                            self._minimap_pixels_to_km(
                                minimap, capture_pixels
                            )
                        )
                        analysis.inside_capture_point = (
                            capture_pixels <= self._capture_zone.radius * 0.96
                        )
                        route = self.route_planner.update(
                            player,
                            inside_zone=analysis.inside_capture_point,
                        )
                        route_target = route.target or self._capture_zone.center
                        if analysis.confirmed_cap and analysis.inside_capture_point:
                            # Keep making headway inside the circle instead of
                            # turning back to a centre marker under the keel.
                            ahead = tuple(player[i] + navigation_pose.heading[i] *
                                          self._capture_zone.radius * .4 for i in (0, 1))
                            if math.dist(ahead, self._capture_zone.center) < self._capture_zone.radius * .88:
                                route_target = ahead
                        analysis.navigation_target_normalized = (
                            route_target[0] / max(minimap.shape[1], 1),
                            route_target[1] / max(minimap.shape[0], 1),
                        )
                        analysis.navigation_source = "minimap_capture_zone"
                        analysis.capture_point_bearing = (
                            self.vision.relative_bearing(
                                navigation_pose, route_target
                            )
                        )
                        analysis.route_phase = route.phase
                        analysis.route_progress = route.progress
                        analysis.route_waypoint = route.waypoint_index
                        analysis.route_arrived = route.arrived
                    else:
                        route = self.route_planner.update(player)
                        analysis.route_phase = route.phase
                        analysis.route_progress = route.progress
                        analysis.route_waypoint = route.waypoint_index
                        analysis.route_arrived = route.arrived
                    if self.generic_center_route_active and not analysis.confirmed_cap:
                        self._apply_generic_objective(analysis)
                    elif (
                        self.opening_autopilot_active
                        and not analysis.confirmed_cap
                        and self.opening_autopilot_target_normalized is not None
                    ):
                        analysis.navigation_target_normalized = (
                            self.opening_autopilot_target_normalized
                        )
                        analysis.navigation_source = "native_autopilot"
                    if (
                        not self.opening_autopilot_active
                        and analysis.navigation_target_normalized is not None
                        and self._battle_map_islands
                    ):
                        final_target = (
                            analysis.navigation_target_normalized[0]
                            * minimap.shape[1],
                            analysis.navigation_target_normalized[1]
                            * minimap.shape[0],
                        )
                        waypoint_planner = self.island_route_planner.waypoint
                        if waypoint_planner is not None:
                            safe_target = waypoint_planner(
                                minimap.shape,
                                player,
                                final_target,
                                self._battle_map_islands,
                            )
                            if safe_target is not None:
                                analysis.capture_point_bearing = (
                                    self.vision.relative_bearing(
                                        navigation_pose, safe_target
                                    )
                                )
                                if math.dist(safe_target, final_target) > 2.0:
                                    analysis.navigation_target_normalized = (
                                        safe_target[0]
                                        / max(minimap.shape[1], 1),
                                        safe_target[1]
                                        / max(minimap.shape[0], 1),
                                    )
                                    analysis.navigation_source = (
                                        "minimap_island_waypoint"
                                    )
                            else:
                                analysis.navigation_blocked = True
                                analysis.navigation_source = "minimap_route_blocked"
                island_risk = None
                if pose is not None and course_heading is not None:
                    try:
                        island_risk = self.vision.find_island_risk(
                            minimap,
                            navigation_pose,
                            island_outlines=self._battle_map_islands,
                        )
                    except TypeError:
                        # Compatibility with test/custom Vision adapters.
                        island_risk = self.vision.find_island_risk(
                            minimap, navigation_pose
                        )
                if island_risk is not None:
                    island_sample = (
                        island_risk.distance,
                        island_risk.avoidance_rudder,
                    )
                if (pose is not None and course_heading is not None and analysis.heading_source == "bow" and self._battle_map_islands
                        and getattr(self.vision, "minimap_bounds_source", None) == "grid"):
                    analysis.coast_checked = True
                    bow_distance = None if island_risk is None else island_risk.distance
                    limit = .022
                    if self.opening_autopilot_active:
                        # A native route owns the helm for its whole leg. Bow
                        # clearance alone never interrupts it: the ship swings
                        # around spawn-side islands and passes close to land
                        # while the game autopilot is healthy. A real grounding
                        # shows up as persistent zero displacement in the
                        # autopilot branch, which reverses before resuming.
                        self._bow_near_streak = 0
                        analysis.bow_near_shore = False
                    else:
                        self._bow_near_streak = 0
                        analysis.bow_near_shore = (
                            bow_distance is not None and bow_distance <= limit)
                    if analysis.bow_near_shore or self._shore_reverse:
                        analysis.stern_water = stern_has_water(minimap, navigation_pose, self._battle_map_islands)
                if pose is not None:
                    eligible_enemies = minimap_enemies
                    pursue_enemies = analysis.secondary_route_checked
                    w, h = minimap.shape[1], minimap.shape[0]
                    reach = float(self.ship.get("secondary", {}).get("range", 11.4))
                    def continuing_pass(point):
                        normal = (point[0]/w, point[1]/h)
                        return (pursue_enemies and self.secondary_course.side is not None
                                and self.secondary_course.associated(normal, observed_at)
                                and self._minimap_pixels_to_km(minimap, math.dist(point, player)) <= reach+1.)
                    if self.generic_center_route_active:
                        eligible_enemies = [point for point in minimap_enemies
                            if continuing_pass(point) or (pursue_enemies and
                                self._minimap_pixels_to_km(minimap, math.dist(point, player)) <= reach+3.)
                            or fallback_contact_allowed(
                                self.vision.relative_bearing(navigation_pose, point),
                                analysis.map_center_bearing, analysis.map_center_distance_km,
                                crossed_center=analysis.fallback_crossed_center)]
                    bearing_limit = .46 if self.generic_center_route_active else (1.0 if pursue_enemies else .55)
                    if pursue_enemies:
                        eligible_enemies = [p for p in eligible_enemies if continuing_pass(p) or
                                            abs(self.vision.relative_bearing(navigation_pose,p)) <= 70/180]
                        bearing_limit = 125/180
                    navigation_enemy = select_forward_navigation_enemy(
                        self.vision,
                        navigation_pose,
                        eligible_enemies,
                        max_abs_bearing=bearing_limit,
                    )
                    if pursue_enemies:
                        width, height = minimap.shape[1], minimap.shape[0]
                        preferred = navigation_enemy[0] if navigation_enemy else None
                        locked = self.navigation_target_lock.update(
                            [(p[0] / width, p[1] / height) for p in eligible_enemies],
                            (preferred[0] / width, preferred[1] / height) if preferred else None,
                            observed_at,
                        )
                        navigation_enemy = select_forward_navigation_enemy(
                            self.vision, navigation_pose,
                            [(locked[0] * width, locked[1] * height)] if locked else [],
                            max_abs_bearing=bearing_limit,
                        )
                    if navigation_enemy is not None:
                        selected_enemy, minimap_pixels, enemy_bearing = (
                            navigation_enemy
                        )
                        diagonal = math.hypot(
                            minimap.shape[1], minimap.shape[0]
                        )
                        analysis.minimap_distance = minimap_pixels / max(
                            diagonal, 1
                        )
                        analysis.minimap_distance_km = (
                            self._minimap_pixels_to_km(
                                minimap, minimap_pixels
                            )
                        )
                        analysis.minimap_target_bearing = enemy_bearing
                        analysis.nearest_enemy_normalized = (
                            selected_enemy[0] / max(minimap.shape[1], 1),
                            selected_enemy[1] / max(minimap.shape[0], 1),
                        )
                        predicted_enemy = None
                        if not analysis.player_pose_cached:
                            velocity = self.enemy_motion.observe(
                                analysis.nearest_enemy_normalized, observed_at
                            )
                            analysis.enemy_velocity_normalized = velocity
                            if velocity is not None:
                                predicted_enemy = self.enemy_motion.predict(
                                    analysis.nearest_enemy_normalized,
                                    observed_at,
                                    12.0,
                                )
                        if predicted_enemy is not None:
                            analysis.enemy_predicted_normalized = predicted_enemy
                            # Aim the pursuit at where the contact will be, but
                            # keep range and the console marker on the actual fix.
                            analysis.minimap_target_bearing = self.vision.relative_bearing(
                                navigation_pose,
                                (
                                    predicted_enemy[0] * minimap.shape[1],
                                    predicted_enemy[1] * minimap.shape[0],
                                ),
                            )
                        if (not self.opening_autopilot_active and pursue_enemies
                                and analysis.coast_checked and not analysis.bow_near_shore
                                and analysis.contact_scan == "observed" and not analysis.navigation_blocked):
                            position = analysis.minimap_player_normalized
                            cap = next(((z["position"],z["radius"]) for z in self._battle_capture_zone_layout
                                        if math.dist(position,z["position"]) <= z["radius"]*.96), None)
                            analysis.secondary_course = self.secondary_course.plan(
                                player=position, heading=analysis.minimap_heading,
                                enemy=predicted_enemy or analysis.nearest_enemy_normalized,
                                reach=reach, span=self.map_span_km,
                                now=observed_at, cap=cap, preferred_side=self.movement.preferred_side,
                                objective=analysis.navigation_target_normalized,
                                follow_detour=analysis.navigation_source == "minimap_island_waypoint",
                                turn_lead_km=self.qe_rudder_shift_seconds * (
                                    self.map_motion.fresh_speed(observed_at) or
                                    self.qe_speed_knots*1.852/3600*float(self.strategy.get("qe_speed_scale",5.22))),
                                allowed=lambda goal: self.secondary_course.clear_leg(
                                    self._battle_map_islands, position, goal,
                                    max(.015,self.qe_safety_clearance_km/self.map_span_km)))
                kinematic_planner = getattr(
                    self.vision,
                    "plan_kinematic_rudder",
                    None,
                )
                if (
                    kinematic_planner is not None
                    and pose is not None
                    and course_heading is not None
                    and not analysis.player_pose_cached
                    and not self.opening_autopilot_active
                    and (self._battle_map_islands or self.generic_center_route_active)
                ):
                    target_normalized, target_kind = (
                        self._kinematic_target_normalized(analysis)
                    )
                    if target_normalized is not None:
                        pixel_target = (target_normalized[0] * minimap.shape[1], target_normalized[1] * minimap.shape[0])
                        if self._battle_map_islands and self.strategy.get("pursue_enemies", False) and not analysis.secondary_course:
                            pixel_target = self.engagement_route_planner.waypoint(
                                minimap.shape, navigation_pose.position, pixel_target, self._battle_map_islands,
                                clearance_ratio=self.qe_safety_clearance_km / self.map_span_km,
                            )
                            if pixel_target is None and self.generic_center_route_active:
                                objective = analysis.navigation_target_normalized
                                if objective is not None:
                                    pixel_target = self.island_route_planner.waypoint(
                                        minimap.shape, navigation_pose.position,
                                        (objective[0] * minimap.shape[1], objective[1] * minimap.shape[0]),
                                        self._battle_map_islands,
                                    )
                                    if pixel_target is not None:
                                        target_kind = "敌方目标无通路，沿中央航路推进"
                            analysis.navigation_blocked = analysis.navigation_blocked or pixel_target is None
                        if analysis.navigation_blocked:
                            # Orient the half-speed forecast without using
                            # an unverified long leg as a driving command.
                            pixel_target = (target_normalized[0] * minimap.shape[1],
                                            target_normalized[1] * minimap.shape[0])
                            target_kind = "受阻处局部绕行"
                        self._sync_manual_helm()
                        held_options = {}
                        forecast_speed = self.map_motion.fresh_speed(observed_at)
                        if self.helm_model.held_rudder:
                            distance = analysis.minimap_distance_km
                            close = distance is not None and distance <= (
                                self.movement.secondary_range_km + (1.0 if self.movement._contact_slowdown else 0.0)
                            )
                            held_options = {"held_steering": True, "throttle_fraction":
                                            .5 if analysis.navigation_blocked or self._recovery_waiting_for_pose else
                                            analysis.secondary_course.throttle if analysis.secondary_course else
                                            .5 if analysis.confirmed_cap and analysis.inside_capture_point else
                                            .5 if close and not analysis.secondary_route_checked else 1.0}
                            if self.drive_profile is not None:
                                forecast_speed, power, source = self._drive_seed(observed_at, forecast_speed)
                                analysis.drive_power_estimate, analysis.drive_seed_source = power, source
                                held_options.update(drive_profile=self.drive_profile, initial_power=power)
                        kinematic_plan = kinematic_planner(
                            minimap.shape,
                            navigation_pose,
                            pixel_target,
                            self._battle_map_islands,
                            speed_knots=self.qe_speed_knots,
                            rudder_shift_seconds=self.qe_rudder_shift_seconds,
                            turning_radius_km=self.qe_turning_radius_km,
                            horizon_seconds=self.qe_prediction_horizon_seconds,
                            safety_clearance_km=self.qe_safety_clearance_km,
                            initial_rudder=self.helm_model.advance(observed_at),
                            preferred_side=self.movement.preferred_side,
                            map_span_km=self.map_span_km,
                            speed_scale=float(self.strategy.get("qe_speed_scale", 5.22)),
                            observed_speed_km_s=forecast_speed,
                            turn_speed_retention=float(self.strategy.get("qe_turn_speed_retention", 0.76 if self.ship.get("type") == "BB" else 0.80)),
                            initial_yaw_rate=self.yaw_motion.fresh_rate(observed_at),
                            yaw_response_seconds=float(self.strategy.get("qe_yaw_response_seconds", 4.0)),
                            **held_options,
                        ) if pixel_target is not None else None
                        if kinematic_plan is not None:
                            analysis.kinematic_rudder = kinematic_plan.rudder
                            analysis.kinematic_all_paths_blocked = getattr(kinematic_plan, "all_paths_blocked", False)
                            analysis.kinematic_avoidance_required = (
                                kinematic_plan.avoidance_required
                            )
                            analysis.kinematic_collision_time_seconds = (
                                kinematic_plan.collision_time_seconds
                            )
                            if (analysis.coast_checked and analysis.kinematic_all_paths_blocked
                                    and analysis.kinematic_collision_time_seconds is not None
                                    and analysis.kinematic_collision_time_seconds <= 30.):
                                analysis.navigation_blocked = True
                            analysis.kinematic_clearance_km = (
                                kinematic_plan.minimum_clearance_km
                            )
                            analysis.kinematic_target = target_kind
                analysis.minimap_contacts = [
                    {
                        "position": [
                            enemy[0] / max(minimap.shape[1], 1),
                            enemy[1] / max(minimap.shape[0], 1),
                        ],
                        "kind": "enemy",
                    }
                    for enemy in minimap_enemies
                ]

                type_detector = getattr(
                    self.vision,
                    "classify_nearby_enemy_ship_types",
                    None,
                )
                if type_detector is not None:
                    detected_types = type_detector(image, minimap)
                    analysis.nearby_enemy_ship_types = {
                        str(value).strip().lower() for value in detected_types
                    }
                analysis.torpedoes_incoming = bool(
                    bool(self.strategy.get("enable_minimap_torpedo_evasion", True))
                    and torpedo_evasion_threat(
                        sum(self._torpedo_samples) >= 2,
                        analysis.minimap_distance_km,
                        analysis.nearby_enemy_ship_types,
                    )
                )

            self._island_samples.append(island_sample)
            stable_island = self._stable_island_risk()
            if (
                island_sample is not None
                and island_sample[0] <= self.movement.island_emergency_distance
                and abs(island_sample[1]) >= 0.2
            ):
                stable_island = island_sample
            if stable_island is not None:
                (
                    analysis.island_distance,
                    analysis.island_avoidance_rudder,
                ) = stable_island
                self._island_avoidance_rudder = stable_island[1]
                # Never carry a one-time island observation into a long turn.
                # Configuration previously requested eight seconds despite
                # the sub-five-second safety contract, which could keep a
                # battleship circling after the obstacle disappeared.
                island_commit = max(
                    0.6,
                    min(
                        float(
                            self.strategy.get(
                                "island_turn_commit_seconds",
                                3.8,
                            )
                        ),
                        4.8,
                    ),
                )
                self._island_avoidance_until = observed_at + island_commit
            elif observed_at < self._island_avoidance_until:
                # A battleship reacts several seconds after helm input. Keep
                # the chosen escape turn through intermittent vision gaps so
                # route steering cannot immediately cancel it.
                analysis.island_distance = (
                    self.movement.island_warning_distance * 0.92
                )
                analysis.island_avoidance_rudder = (
                    self._island_avoidance_rudder
                )
            if (
                analysis.kinematic_avoidance_required
                and analysis.kinematic_rudder is not None
            ):
                # The same predicted safe side also guides stuck recovery.
                analysis.island_avoidance_rudder = analysis.kinematic_rudder

            viewport_enemies = self.vision.find_enemies_in_viewport(image)
            if len(viewport_enemies) > 8:
                logger.warning(
                    "拒绝异常主视野检测: %s 个敌舰候选", len(viewport_enemies)
                )
                viewport_enemies = []
            viewport_enemies = self.viewport_target_filter.update(viewport_enemies)
            if viewport_enemies:
                analysis.enemies = viewport_enemies
                analysis.enemy_source = "viewport"
                analysis.visible_target = True
                center_x = width / 2
                (
                    target_track,
                    nearest,
                    observation,
                    evidence,
                    stable_distance,
                ) = self._update_target_distance(
                    image,
                    viewport_enemies,
                    observed_at,
                    center_x,
                )
                analysis.target_offset_x = max(
                    -1.0,
                    min((nearest[0] - center_x) / max(center_x, 1), 1.0),
                )
                if target_track is not None:
                    analysis.target_viewport_point = target_track.point
                    analysis.target_track_id = target_track.track_id
                    if stable_distance is not None:
                        analysis.target_distance_km = stable_distance.value_km
                        analysis.distance_confidence = stable_distance.confidence
                displayed_evidence = observation or evidence
                if displayed_evidence is not None:
                    analysis.distance_ocr_raw = displayed_evidence.raw_text
                    if analysis.target_distance_km is None:
                        analysis.distance_confidence = displayed_evidence.confidence
            elif minimap_enemies:
                analysis.enemies = minimap_enemies
                analysis.enemy_source = "minimap"
                self.viewport_target_tracker.update([], preferred_x=width / 2)
                self.distance_filter.update(observed_at, None, None)
            else:
                self.viewport_target_tracker.update([], preferred_x=width / 2)
                self.distance_filter.update(observed_at, None, None)

        self._observe_survival_hazards(image, analysis, observed_at)
        if self.tick % 3 == 0:
            self._cached_reload = self.vision.reload_ready(
                self.vision.find_reload_bar(image)
            )
        speed_reader = getattr(self.vision, "read_speed_knots", None)
        # While cruising, a fresh multi-frame displacement supplies the
        # cruising speed without an extra synchronous OCR pass on the helm
        # path. Do not replace low-speed/stall evidence with quantized pixels.
        map_speed = self.map_motion.fresh_speed(observed_at)
        speed_scale = max(0.1, float(self.strategy.get("qe_speed_scale", 5.22)))
        map_knots = map_speed / (speed_scale * 1.852 / 3600.0) if map_speed is not None else None
        use_map_speed = (analysis.in_battle and not analysis.player_pose_cached
                         and (self.opening_autopilot_active or
                              (self.generic_center_route_active and self.helm_model.held_rudder))
                         and map_knots is not None and 5.0 <= map_knots <= self.qe_speed_knots * 1.35)
        # Expensive frames can take several seconds. A tick-count cadence
        # let the four-second cache expire before its next scheduled read.
        # Refresh on elapsed capture time, keeping the freshness bound intact.
        if (analysis.in_battle and not use_map_speed and speed_reader is not None
                and observed_at - self._last_speed_ocr_attempt_at >= 2.0):
            self._last_speed_ocr_attempt_at = observed_at
            try:
                speed_knots = speed_reader(
                    image,
                    getattr(self.distance_reader, "backend", None),
                )
                if speed_knots is not None:
                    self._cached_speed_knots = float(speed_knots)
                    self._cached_speed_observed_at = observed_at
            except Exception:
                logger.debug("航速 OCR 本帧不可用", exc_info=True)
        analysis.speed_knots = (
            self._cached_speed_knots
            if observed_at - self._cached_speed_observed_at <= 4.0
            else None
        )
        if use_map_speed:
            analysis.speed_knots = map_knots
            analysis.speed_source = "minimap_displacement"
        elif analysis.speed_knots is not None:
            analysis.speed_source = "hud_ocr"
        analysis.reload_ready = self._cached_reload
        analysis.movement_verified = self.movement_verified

        if self.tick % 20 == 0:
            self.vision.save_debug_frame(
                self._debug_dir / f"full_{self.tick:04d}.png",
                image,
            )
            logger.info(
                "视觉: 敌人=%s 来源=%s 目标距离=%s 小地图网格=%s 中央点=%s 点内=%s 前方岛距=%s",
                len(analysis.enemies),
                analysis.enemy_source,
                "未知"
                if analysis.target_distance_km is None
                else f"{analysis.target_distance_km:.1f}km",
                "未知"
                if analysis.minimap_distance_km is None
                else f"{analysis.minimap_distance_km:.1f}km",
                "未知"
                if analysis.capture_point_distance_km is None
                else f"{analysis.capture_point_distance_km:.1f}km",
                "是" if analysis.inside_capture_point else "否",
                "安全"
                if analysis.island_distance is None
                else f"{analysis.island_distance:.2f}",
            )

        return analysis

    def _record_health_transition(self, image, health, observed_at, layout, *, defer=False):
        """Snapshot HP evidence now; optionally encode after time-critical input."""
        root = getattr(self, "blockage_diagnostic_root", None)
        if root is None:
            return
        try:
            previous = self.last_analysis
            before = previous if previous is not None and previous.in_battle else None
            evidence = {
                "root": root, "attempt": self.tick + 1,
                "before_image": None if before is None else before.image,
                "after_image": image,
                "before_layout": deepcopy({} if before is None else before.hud_layout),
                "details": {
                    "previous_health": self._cached_health, "health": health,
                    "previous_read_age_seconds": round(observed_at - self._health_observed_at, 3),
                    "source": "numeric_hp_change", "hud_layout": deepcopy(layout),
                },
            }
            if defer:
                pending = getattr(self, "_pending_health_evidence", None)
                if pending is None:
                    pending = self._pending_health_evidence = deque(maxlen=4)
                pending.append(evidence)
            else:
                BattleBot._write_health_transition_evidence(self, evidence)
        except Exception:
            logger.debug("血量变化诊断暂不可用，继续战斗", exc_info=True)

    def _write_health_transition_evidence(self, evidence):
        trace = getattr(self, "_health_reading_trace", None)
        if trace is None:
            trace = self._health_reading_trace = BlockageTrace(
                evidence["root"], "health_reading", maximum=60, context_frames=0,
                lossless=True,
            )
        details = evidence["details"]
        if evidence["before_image"] is not None:
            trace.record(
                evidence["before_image"], state=ScreenState.BATTLE,
                action="health_change", attempt=evidence["attempt"], phase="before",
                details={**details, "hud_layout": evidence["before_layout"]},
            )
        trace.record(
            evidence["after_image"], state=ScreenState.BATTLE,
            action="health_change", attempt=evidence["attempt"], phase="after",
            details=details,
        )

    def _flush_health_transition_evidence(self):
        """Write only queued images; never re-observe HP or emit game input."""
        pending = getattr(self, "_pending_health_evidence", None)
        while pending:
            evidence = pending.popleft()
            try:
                BattleBot._write_health_transition_evidence(self, evidence)
            except Exception:
                logger.debug("延后写入血量变化诊断失败，继续战斗", exc_info=True)

    def _stable_island_risk(self):
        """Accept three matching terrain observations from the latest five."""
        required = 3
        if len(self._island_samples) < required:
            return None
        samples = [sample for sample in self._island_samples if sample is not None]
        if len(samples) < required:
            return None
        samples = samples[-required:]
        distances = [sample[0] for sample in samples]
        if max(distances) - min(distances) > 0.060:
            return None
        sides = [sample[1] for sample in samples if abs(sample[1]) >= 0.5]
        positive = sum(side > 0 for side in sides)
        negative = sum(side < 0 for side in sides)
        if max(positive, negative) < 2:
            return None
        side = 1.0 if positive > negative else -1.0
        distance = sum(distances) / len(distances)
        return distance, side

    def _distance_candidate_ids(self, candidates):
        identified = []
        active = self.viewport_target_tracker.active
        for index, candidate in enumerate(candidates[:3]):
            provisional_id = f"candidate-{index}"
            if active is not None and math.dist(candidate, active.point) <= (
                self.viewport_target_tracker.match_radius
            ):
                provisional_id = active.track_id
            identified.append((candidate, provisional_id))
        return identified

    def _record_ocr_error(self, error):
        self._ocr_failures += 1
        if self._ocr_failures <= 3 or self._ocr_failures % 20 == 0:
            logger.warning("目标距离 OCR 失败: %s", error)

    def _update_target_distance(
        self,
        image,
        viewport_enemies,
        observed_at,
        center_x,
    ):
        candidates = self.viewport_target_tracker.ordered_candidates(
            viewport_enemies,
            preferred_x=center_x,
        )
        observation = None
        evidence = None
        target_track = None
        ocr_interval = float(
            self.strategy.get("distance_ocr_interval_seconds", 0.18)
        )
        should_read_ocr = (
            self.distance_filter.stable is None
            or observed_at - self._last_ocr_at >= max(ocr_interval, 0.05)
        )

        if self._distance_ocr_async:
            result = self.distance_ocr_service.poll()
            if result is not None:
                self.events.publish(
                    "distance.observed",
                    execution_provider=self.ocr_provider,
                    point=result.point,
                    value_km=None
                    if result.observation is None
                    else result.observation.value_km,
                    confidence=0.0
                    if result.observation is None
                    else result.observation.confidence,
                    accepted=bool(
                        result.observation is not None
                        and result.observation.accepted
                    ),
                    raw_text=""
                    if result.observation is None
                    else result.observation.raw_text,
                    error=result.error,
                )
                if result.error:
                    self._record_ocr_error(result.error)
                else:
                    self._ocr_failures = 0
                evidence = result.evidence
                if viewport_enemies and result.point is not None and result.observation is not None:
                    current_point = min(
                        viewport_enemies,
                        key=lambda point: math.dist(point, result.point),
                    )
                    if math.dist(current_point, result.point) <= (
                        self.viewport_target_tracker.match_radius * 1.5
                    ):
                        target_track = self.viewport_target_tracker.adopt(current_point)
                        observation = replace(
                            result.observation,
                            target_track_id=target_track.track_id,
                        )
            if target_track is None:
                target_track = self.viewport_target_tracker.match_active(
                    viewport_enemies
                )
            if should_read_ocr and not self.distance_ocr_service.pending:
                submitted = self.distance_ocr_service.submit(
                    image,
                    self._distance_candidate_ids(candidates),
                    captured_at=observed_at,
                )
                if submitted:
                    self._last_ocr_at = observed_at
        elif should_read_ocr:
            for candidate, provisional_id in self._distance_candidate_ids(candidates):
                try:
                    candidate_observation = self.distance_reader.read(
                        image,
                        candidate,
                        provisional_id,
                        captured_at=observed_at,
                    )
                    self._ocr_failures = 0
                except Exception as error:
                    self._record_ocr_error(error)
                    self.events.publish(
                        "distance.observed",
                        point=candidate,
                        accepted=False,
                        error=str(error),
                    )
                    continue
                self.events.publish(
                    "distance.observed",
                    execution_provider=self.ocr_provider,
                    point=candidate,
                    value_km=None
                    if candidate_observation is None
                    else candidate_observation.value_km,
                    confidence=0.0
                    if candidate_observation is None
                    else candidate_observation.confidence,
                    accepted=bool(
                        candidate_observation is not None
                        and candidate_observation.accepted
                    ),
                    raw_text=""
                    if candidate_observation is None
                    else candidate_observation.raw_text,
                )
                if candidate_observation is not None and (
                    evidence is None
                    or candidate_observation.confidence > evidence.confidence
                ):
                    evidence = candidate_observation
                if candidate_observation is not None and candidate_observation.accepted:
                    target_track = self.viewport_target_tracker.adopt(candidate)
                    observation = replace(
                        candidate_observation,
                        target_track_id=target_track.track_id,
                    )
                    break
            self._last_ocr_at = observed_at
        if target_track is None:
            target_track = self.viewport_target_tracker.match_active(viewport_enemies)

        if target_track is not None:
            stable_distance = self.distance_filter.update(
                observed_at,
                target_track.track_id,
                observation,
            )
            nearest = target_track.point
        else:
            stable_distance = self.distance_filter.update(observed_at, None, None)
            nearest = candidates[0] if candidates else None
        return target_track, nearest, observation, evidence, stable_distance

    def _ai_fast_analysis(self):
        """Screenshot-only state while the AI owns the battle.

        The model reads the picture itself, so no OCR runs under AI control:
        neither the deterministic drivers nor a low-frequency HP reader. Only
        colour/geometry screen classification stays, because the lifecycle
        still needs positive evidence for battle and result pages. HP is
        left unrecognised on purpose; the model sees the HP bar in the frame.
        """
        try:
            image = self.vision.grab(self.hwnd, allow_stale=True)
        except Exception:
            return None
        try:
            state = self.vision.classify_screen(image)
        except Exception:
            state = ScreenState.UNKNOWN
        raw_ended = state == ScreenState.RESULTS
        if raw_ended:
            self._ended_state_streak += 1
        else:
            self._ended_state_streak = 0
        height, width = image.shape[:2]
        analysis = BattleAnalysis(image=image, width=width, height=height)
        analysis.in_battle = state == ScreenState.BATTLE
        analysis.ended = self._ended_state_streak >= 2
        analysis.frame_observed_at = time.monotonic()
        if not getattr(self, "_ai_fast_logged", False):
            self._ai_fast_logged = True
            logger.info(
                "[AI] AI 接管：状态全部由模型看截图判断，不再运行 OCR"
                "（仅保留颜色/几何画面分类用于进出战斗判定）"
            )
        return analysis

    def _keep_fixed_window_size(self):
        """Re-assert the fixed client size while the game is live.

        The client can resize itself when it finishes loading a battle or
        when its own settings are applied, so one launch-time resize is not
        enough; a low-rate re-check keeps the HUD and click map stable.
        """
        size = configured_game_window_size()
        if size is None:
            return
        now = time.monotonic()
        if now - getattr(self, "_window_size_checked_at", 0.0) < 2.5:
            return
        self._window_size_checked_at = now
        try:
            hwnd = int(getattr(self, "hwnd", 0) or 0)
            if not hwnd:
                return
            if is_fullscreen_window(hwnd):
                if not getattr(self, "_fullscreen_kept_logged", False):
                    self._fullscreen_kept_logged = True
                    logger.info("[操作] 游戏全屏运行，保持全屏，不调整窗口尺寸")
                return
            fit_game_window(hwnd, size)
        except Exception:
            logger.debug("固定窗口尺寸复检失败", exc_info=True)

    @perf.timed("战斗帧", slow_ms=700)
    def combat_tick(self):
        self._keep_fixed_window_size()
        ai = getattr(self, "ai", None)
        if ai is not None and getattr(ai, "operate", False):
            fast = self._ai_fast_analysis()
            if fast is None:
                # A screenshot-less tick must not fall back to OCR while the
                # model owns control; hold the previous state for one frame.
                if self.last_analysis is not None:
                    self._finish_tick(self.last_analysis)
                return "waiting"
            self.last_analysis = fast
            if fast.in_battle:
                self._unknown_since = None
                if ai.tick(fast, time.monotonic()):
                    self._finish_tick(fast)
                    return "ai"
            if getattr(ai, "operate", False):
                analysis = fast
            else:
                # The operator disarmed itself (heartbeat timeout or a manual
                # pause): hand the tick back to the deterministic OCR driver.
                analysis = self.analyze()
                self.last_analysis = analysis
        else:
            analysis = self.analyze()
            self.last_analysis = analysis
        if analysis.ended:
            # Screen classification is intentionally tentative here.  Keep
            # the existing telegraph/rudder until the lifecycle confirms the
            # result page on consecutive frames; a single false result frame
            # must not stop an otherwise active battle.
            pause = getattr(self.gamepad, "pause_automation", None)
            if pause is not None:
                pause()
            self.events.publish("battle.ended", tick=self.tick)
            return "ended"

        if analysis.health_recognized and analysis.health <= 0.0:
            # Only release an automation-held key; do not issue new commands.
            self._unknown_since = None
            self._release_manual_steering()
            self.last_movement_command = None
            self.last_movement_reason = "舰船生命值为0，停止下发指令并等待结算画面"
            self._last_movement_mode = "awaiting_results"
            self._finish_tick(analysis)
            return "waiting"
        if not analysis.in_battle:
            # A single missed/transition frame must not pull the engine from
            # FULL to STOP. Release steering only and wait for positive result
            # evidence; this also covers the spectator period after death.
            pause = getattr(self.gamepad, "pause_automation", None)
            if pause is not None:
                pause()
            else:
                release = getattr(self.gamepad, "release_steering", None)
                if release is not None:
                    release()
            now = time.monotonic()
            if self._unknown_since is None:
                self._unknown_since = now
            if now - self._unknown_since >= self._post_battle_grace_seconds:
                self.gamepad.stop()
                raise SafetyFault("战斗中连续多帧无法确认战斗 HUD，已停止控制")
            self._finish_tick(analysis)
            return "waiting"

        self._unknown_since = None

        now = time.monotonic()
        if self.ai is not None and self.ai.observe:
            # AI operation owns the helm completely: the deterministic rules
            # below are skipped for this tick. Observation mode alone still
            # publishes the frame/state and lets the normal rules drive.
            if self.ai.tick(analysis, now):
                self._finish_tick(analysis)
                return "ai"
        self._execute_rules(analysis, now)
        self._finish_tick(analysis)
        return "combat"

    def mark_manual_pause(self):
        """Expose a pause and release only any automation-held rudder key."""
        ai = getattr(self, "ai", None)
        if ai is not None:
            ai.release(clear_queue=True)
        self._release_manual_steering()
        if hasattr(self, "_torpedo_acquisition_samples"):
            self._finish_torpedo_acquisition(None, "intervention", time.monotonic())
            self._torpedo_acquisition_samples.clear()
            self._torpedo_acquisition_last_sample = None
        self._health_loss_tracker.reset()
        self._health_observed_at = float("-inf")
        self._last_health_ocr_attempt_at = float("-inf")
        self._fire_samples.clear()
        self._flood_samples.clear()
        self._flood_status_samples.clear()
        self.stuck_recovery.cancel()
        self.native_route_watchdog.reset()
        self._clear_route_loss()
        self._autopilot_stall_since = None
        self._pursuit_contact_samples.clear()
        was_active = self._manual_intervention_active
        was_latched = self._manual_intervention_latched
        web_paused = bool(getattr(self.intervention, "web_paused", False))
        latched = bool(getattr(self.intervention, "latched", False))
        trigger = str(getattr(self.intervention, "last_trigger", ""))
        pause_source = (
            "网页手动暂停"
            if web_paused
            else "用户切屏"
            if trigger == "window_switch"
            else "切屏后的鼠标操作"
            if trigger == "background_mouse"
            else "用户键盘介入"
        )
        self.last_movement_reason = (
            f"{pause_source}：停止截图、切窗和全部游戏指令；"
            + (
                "强制暂停：需在控制台或浮窗点击继续"
                if latched
                else (
                    f"静默 {float(getattr(self.intervention, 'pause_seconds', 5.0)):.0f} "
                    "秒后自动恢复"
                )
            )
        )
        self._manual_intervention_active = True
        self._port_recheck_required = True
        self._manual_intervention_latched = latched
        self._last_movement_mode = "manual_pause"
        if not was_active:
            logger.info(
                "[USER] %s，立即冻结截图、切窗及全部游戏指令；%s",
                pause_source,
                "等待网页继续"
                if web_paused
                else (
                    f"连续 {float(getattr(self.intervention, 'pause_seconds', 5.0)):.0f} "
                    "秒无操作后自动恢复，"
                    f"持续操作满 {float(getattr(self.intervention, 'latch_seconds', 20.0)):.0f} "
                    "秒将锁定暂停"
                ),
            )
        if latched and not was_latched and not web_paused:
            logger.warning(
                " [USER] 持续切屏/键盘/后台鼠标操作达到 %.0f 秒，已强制暂停；需在控制台或浮窗点击继续",
                float(getattr(self.intervention, "latch_seconds", 20.0)),
            )

    def finish_manual_pause(self):
        """Clear the pause display even when the next scene is not a live HUD."""
        if self._manual_intervention_active and not self.movement_verified:
            self.feedback.reset()
        self._manual_intervention_active = False
        self._manual_intervention_latched = False
        if self._last_movement_mode == "manual_pause":
            self._last_movement_mode = None
            self.last_movement_reason = "暂停已解除，等待重新确认场景"

    def _observe_console_trail(self, position, now, source):
        previous = self._minimap_trail[-1] if self._minimap_trail else None
        last_seen = self._minimap_trail_seen_at
        self._minimap_trail_seen_at = now
        if previous is not None and (
            source == "reacquired" or last_seen is None or not 0 < now - last_seen <= 5.
            or math.dist(previous, position) > .04
        ):
            self._minimap_trail.append(None)
            previous = None
        if previous is None or math.dist(previous, position) >= .004:
            self._minimap_trail.append(position)

    def _apply_recovery(self, recovery, now):
        if self.intervention.poll(self.gamepad, time.monotonic()):
            self.mark_manual_pause()
            return
        self.feedback.reset()
        self.movement_feedback_failures = 0
        self.movement_verified = False
        if recovery.phase == "reverse_clear":
            reverse = getattr(self.gamepad, "reverse_escape", None)
            if reverse is None:
                self.stuck_recovery.cancel()
                self.gamepad.stop()
                raise RuntimeError("输入后端不支持倒船脱困，已停止驾驶")
            reverse()
            reason = "持续低速或无位移，先倒船脱困，完成后重新规划航路"
        else:
            # Keep the replan pending if focus/input fails while stopping.
            self.stuck_recovery.reverse_until = now
            self.gamepad.set_movement(0.0, 0.0)
            self.route_planner.replan()
            self.island_route_planner.reset()
            self.engagement_route_planner.reset()
            self.movement.reset()
            self.map_motion = MapMotion()
            self.enemy_motion.reset()
            self._recovery_waiting_for_pose = True
            self.stuck_recovery.reverse_until = None
            reason = "倒船完成，停车并清除旧航路，等待新船位重新规划"
        if recovery.phase == "reverse_clear" and self.stuck_recovery.recovery_loops:
            reason += (
                f"；检测到重复脱困位置（第 {self.stuck_recovery.recovery_loops} 次），"
                "倒船结束后按新画面的净空重新验证转向"
            )
        self._record_applied_helm(0.0, time.monotonic())
        self.last_movement_command = None
        self.last_movement_reason = reason
        mode = f"recovery:{recovery.phase}"
        if mode != self._last_movement_mode:
            logger.warning("[自动脱困] %s", reason)
        self._last_movement_mode = mode

    @staticmethod
    def _has_verified_local_turn(analysis):
        return bool(
            analysis.coast_checked and not analysis.player_pose_cached
            and analysis.kinematic_rudder is not None and abs(analysis.kinematic_rudder) >= .2
            and not analysis.kinematic_all_paths_blocked
            and analysis.kinematic_clearance_km is not None and analysis.kinematic_clearance_km > 0
        )

    def _guard_coast(self, analysis, now):
        """Predictive avoidance belongs to steering; stopping requires a grounding."""
        if getattr(self, "opening_autopilot_active", False):
            return False
        fresh = analysis.coast_checked and not analysis.player_pose_cached
        if not (self._shore_hold or self._shore_reverse):
            guard = getattr(self, "_grounding_watchdog", None)
            if guard is None:
                self._grounding_watchdog = guard = NativeRouteWatchdog()
            # An unreadable speed must not disable grounding detection; the
            # position anchor still rejects a ship that is actually moving.
            speed = analysis.speed_knots
            if speed is None and fresh and analysis.bow_near_shore:
                speed = 0.0
            if not guard.stalled(now, analysis.minimap_player_normalized, speed,
                                 cached=not (fresh and analysis.bow_near_shore),
                                 timeout=8., low_speed=1.5):
                return False
        if self._shore_reverse:
            if not fresh or not analysis.stern_water:
                self.stuck_recovery.reverse_until = now
            cmd = self.stuck_recovery.update(now, None, 0.)
            if cmd is not None:
                self._apply_recovery(cmd, now)
            if self.stuck_recovery.reverse_until is None:
                self._shore_reverse = False
            return True
        if (self._shore_hold and self._recovery_waiting_for_pose
                and self._has_verified_local_turn(analysis)):
            # A valid half-speed turn lets us exit the grounding hold
            # even if the old bow ray is still pointed at the island.
            self._shore_hold = False
            self._shore_clear_frames = 0
            self._grounding_watchdog.reset()
            return False
        if not self._shore_hold and not (fresh and analysis.bow_near_shore):
            return False
        if self.intervention.poll(self.gamepad, time.monotonic()):
            self.mark_manual_pause()
            return True
        if not self._shore_hold:
            # Do not trust the cached gear or pulse FULL ahead at the coast.
            brake = getattr(self.gamepad, "brake_at_shore", None)
            if brake is not None:
                brake()
            else:
                self.gamepad.set_movement(0., 0.)
            self._record_applied_helm(0., time.monotonic())
            self.feedback.reset()
            self.stuck_recovery.cancel()
            self._shore_hold = True
            self._shore_hold_since = now
            self.last_movement_command = None
            self.last_movement_reason = "船头贴岸，停车；确认船尾水域后才允许短倒船"
            self._last_movement_mode = "shore_brake"
            frame_monitor.note_event(self.vision, "coast_brake", self.last_movement_reason)
            logger.warning(self.last_movement_reason)
        if not fresh or analysis.bow_near_shore:
            self._shore_clear_frames = 0
        else:
            self._shore_clear_frames += 1
            if self._shore_clear_frames >= 2:
                self._shore_hold = False
                self._shore_clear_frames = 0
                self._shore_reverse_attempts = 0
                self.island_route_planner.reset()
                self.engagement_route_planner.reset()
                return False
        held = now - self._shore_hold_since
        slow = analysis.speed_knots is None or abs(analysis.speed_knots) <= 2.
        # A beached bow with an unreadable stern must not park the ship for the
        # rest of the match: after 12 s, back off briefly even without a
        # confirmed clear stern, then let the planner try again. Cap the
        # attempts so the hold cannot turn into a reverse loop.
        stern_ok = analysis.stern_water
        unconfirmed_escape = held >= 12. and self._shore_reverse_attempts < 2
        if ((stern_ok or unconfirmed_escape) and slow and held >= 2.
                and now >= self.stuck_recovery.cooldown_until
                and ((fresh and analysis.bow_near_shore) or held >= 8.)):
            self._shore_reverse = True
            self._shore_reverse_attempts += 1
            self._apply_recovery(self.stuck_recovery.begin_reverse(
                now, escape_rudder=analysis.island_avoidance_rudder,
                seconds=6. if stern_ok else 3.), now)
        elif (not stern_ok and held >= 12.
                and self._shore_reverse_attempts >= 2):
            # Two short back-offs did not clear the bow. Release the hold so
            # the A/D planner can choose a different heading instead of
            # waiting forever for a stern reading that never arrives.
            self._shore_hold = False
            self._shore_clear_frames = 0
            self._shore_reverse_attempts = 0
            self._grounding_watchdog.reset()
            return False
        return True

    def _recheck_delayed_helm(self, analysis, avoidance_rudder=0.):
        """An expensive OCR tick may keep its plan, but not its old input proof."""
        stamp = analysis.frame_observed_at
        if stamp is None:
            return True
        now = time.monotonic()
        analysis.steering_frame_age_ms = round(max(0., now - stamp) * 1000, 1)
        if getattr(getattr(self.vision, "last_frame_quality", None), "reason", None) == "capture_stale":
            return False
        if 0 <= now - stamp <= 2.5:
            return True
        if not 0 <= now - stamp <= 10. or analysis.player_pose_cached:
            return False
        try:
            fresh = self.vision.grab(self.hwnd)
            if fresh.shape[:2] != (analysis.height, analysis.width):
                return False
            fix = read_helm_fix(self.vision, fresh, analysis.minimap_geometry, self._battle_map_islands)
            if fix is None or analysis.minimap_player_normalized is None or analysis.minimap_heading is None:
                return False
            raw = self.vision.classify_screen(fresh)
            # Only the unambiguous measured HUD may skip full scene OCR.
            # Any competing page evidence still uses the normal classifier.
            clear_hud = (raw == ScreenState.BATTLE
                         and getattr(self.vision, "has_measured_battle_hud", lambda _: False)(fresh)
                         and not self.vision.has_port_button_candidate(fresh)
                         and not self.vision._is_port_ship_bar(fresh)
                         and not self.vision._has_loading_start_action(fresh))
            if not clear_hud:
                resolve = getattr(self, "runtime_screen_classifier", None)
                if (resolve(fresh) if resolve else raw) != ScreenState.BATTLE:
                    return False
            live_hp = self.vision.read_health_fraction(fresh, getattr(self.distance_reader, "backend", None))
            if live_hp is None or not 0 < live_hp <= 1:
                return False
            point = fix.point
            if fix.bow_near_shore and not (avoidance_rudder and fix.avoidance_rudder
                                            and avoidance_rudder * fix.avoidance_rudder > 0):
                return False
            # A substantial turn, cap crossing or lost contact calls for a new
            # plan rather than replaying the previous A/D or FULL instruction.
            if math.dist(point, analysis.minimap_player_normalized) > .018:
                return False
            norm = math.hypot(*fix.heading) * math.hypot(*analysis.minimap_heading)
            dot = sum(a*b for a, b in zip(fix.heading, analysis.minimap_heading))
            if not norm > .25 or not dot / norm >= math.cos(math.radians(15)):
                return False
            if analysis.confirmed_cap and analysis.capture_zone_center_normalized and analysis.capture_zone_radius_normalized:
                inside = math.dist(point, analysis.capture_zone_center_normalized) <= analysis.capture_zone_radius_normalized
                if inside != analysis.inside_capture_point:
                    return False
            if analysis.secondary_course is not None:
                h, w = fix.minimap.shape[:2]
                enemies, _ = self.vision.analyze_minimap(fix.minimap)
                contact = analysis.nearest_enemy_normalized
                if contact is None or sum(math.dist((x/w, y/h), contact) <= .025 for x, y in enemies) != 1:
                    return False
            return time.monotonic() - now <= 2.5
        except Exception:
            logger.debug("旧舵令复核失败，等待下一张战斗画面", exc_info=True)
            return False

    def _torpedo_navigation_veto(self, frame, analysis):
        """Only hard safety states suspend a torpedo attack.

        A bow near the shore or an unreadable coast fix does not affect the
        launcher: the pre-fire checks here used to cancel most close-range
        attacks in island-heavy fights. Steering keeps its own shore guards.
        """
        if analysis.torpedoes_incoming:
            return "torpedo_evasion"
        if getattr(self, "_shore_hold", False) or getattr(self, "_shore_reverse", False):
            return "shore_recovery"
        return None

    def _execute_rules(self, analysis: BattleAnalysis, now: float):
        paused = bool(self.intervention.poll(self.gamepad, now))
        if not paused and getattr(self.intervention, "resume_scene_pending", False) is True:
            # Continue may arrive during OCR. Only the lifecycle can validate
            # the new scene and acknowledge the resume request.
            self._clear_route_loss()
            return
        if paused:
            # Freeze command generation only. Do not release rudder or change
            # the latched engine telegraph: the ship keeps executing the last
            # accepted command while the player interacts.
            self.mark_manual_pause()
            return

        if getattr(self, "_autopilot_hud_lost_pending", False):
            self._autopilot_hud_lost_pending = False
            if self.opening_autopilot_active and not self.native_autopilot_abandoned:
                self.request_autopilot_retry(
                    "原生航线掉线（左下角提示消失），交小地图 A/D 驾驶")
                return

        if self._manual_intervention_active:
            source = (
                "网页点击继续"
                if getattr(self.intervention, "resumed_from_web", False)
                else (
                    f"连续 {float(getattr(self.intervention, 'pause_seconds', 5.0)):.0f} "
                    "秒无键盘操作"
                )
            )
            logger.info("[SYSTEM] %s，重新识别当前战斗状态并恢复控制", source)
            self.finish_manual_pause()

        # Survival consumables are independent from steering.  They must be
        # evaluated before the native-autopilot branch returns; otherwise R/T
        # could remain unused for the whole opening route.
        if not self._execute_survival_consumables(analysis, now):
            return

        if self._guard_coast(analysis, now):
            return

        # A torpedo attack is independent from rudder ownership: it may be
        # performed while the game's native autopilot is steering. The action
        # itself remains gated by live OCR distance, green launcher arc and a
        # stable white prediction cone; a missing cue sends no fire click.
        # Camera acquisition owns neither the helm nor the weapons. A single
        # scan step invalidates this tick's old viewport/navigation sample.
        if self._acquire_torpedo_target(analysis, now):
            return
        torpedo_started = time.monotonic()
        receipt_only = getattr(self, "_torpedo_receipt", None) is not None
        self._try_torpedo_attack(analysis, now)
        if self._shore_hold:
            return
        if self._intervention_command_paused():
            return
        if not receipt_only and time.monotonic() - torpedo_started > .5:
            # Aiming changes the camera and may take several fresh frames.
            # Keep the current helm until the next tick rebuilds navigation;
            # never issue a new turn using the pre-aim viewport and map sample.
            return

        if self.opening_autopilot_active:
            self.stuck_recovery.cancel()
        if self.stuck_recovery.reverse_until is not None:
            if analysis.torpedoes_incoming:
                self.stuck_recovery.cancel()
            else:
                # An armed reverse owns propulsion even during a pose outage.
                # Do not plan or replay a forward command until the replan tick.
                recovery = self.stuck_recovery.update(now, None, 0.0)
                self._apply_recovery(recovery, now)
                return

        if self.opening_autopilot_active:
            if self._autopilot_reverse_until is not None:
                if now < self._autopilot_reverse_until:
                    if not self._autopilot_reverse_sent:
                        # One S-notch sequence owns the whole reverse window;
                        # re-issuing it every OCR frame logged the same
                        # manoeuvre several times and looked like repeated
                        # reversing in the console.
                        self.gamepad.reverse_escape()
                        self._autopilot_reverse_sent = True
                    self.last_movement_command = None
                    self.last_movement_reason = (
                        "自动航行卡住，倒车脱困中；完成后交小地图闭环驾驶"
                    )
                    self._last_movement_mode = "autopilot_reverse"
                    return
                self._autopilot_reverse_until = None
                self._autopilot_reverse_sent = False
                # The reverse already cancelled the game's own route. Do not
                # pulse W here; that would drive forward into the same coast
                # before closed-loop steering has a fresh plan.
                self.request_autopilot_retry(
                    "倒车脱困完成，交小地图闭环驾驶",
                    synchronize_forward=False,
                )
                return
            # Only the end of the native leg may hand the helm over; raw
            # circle guesses and planned bends may not.
            if self._native_autopilot_started_at is None:
                self._native_autopilot_started_at = now
            route_age = max(0.0, now - self._native_autopilot_started_at)
            if self.native_route_watchdog.lost_indicator(
                now, analysis.autopilot_hud_visible, analysis.speed_knots,
                grace=route_age < float(self.strategy.get("autopilot_start_grace_seconds", 30.0)),
                timeout=float(self.strategy.get("autopilot_lost_hud_seconds", 30.0)),
            ):
                self.request_autopilot_retry(
                    "自动驾驶文字持续消失且舰船持续低速，小地图驾驶接管"
                )
                return
            # Close contact or a confirmed cap may slow the ship to the half
            # telegraph, but never to STOP and never by touching the rudder.
            # The native route keeps steering.
            slow_down = False
            position = analysis.minimap_player_normalized
            if not analysis.player_pose_cached and position is not None:
                distance = analysis.minimap_distance_km
                if distance is None and analysis.target_distance_km is not None:
                    distance = analysis.target_distance_km
                reach = float(self.ship.get("secondary", {}).get("range", 11.4))
                contact = (
                    distance is not None and 0 < distance <= reach
                    and analysis.nearest_enemy_normalized is not None
                    and analysis.minimap_target_bearing is not None
                    and abs(analysis.minimap_target_bearing) <= 125/180
                )
                previous = getattr(self, "_native_contact_last", None)
                if previous is None or now - previous[0] > 3.0 or now <= previous[0] or (
                    contact and previous[1] is not None
                    and math.dist(previous[1], analysis.nearest_enemy_normalized) > 0.03
                ):
                    self._pursuit_contact_samples.clear()
                self._native_contact_last = (now, analysis.nearest_enemy_normalized)
                self._pursuit_contact_samples.append(contact)
                contact_ready = (
                    len(self._pursuit_contact_samples) == 3
                    and all(self._pursuit_contact_samples))
                # A hostile or neutral (red/white) point is the objective to
                # take; a friendly green one is not worth slowing for.
                inside_target_cap = any(
                    zone.get("state") in {"neutral", "hostile"}
                    and math.dist(position, zone["position"]) <= zone["radius"] * .96
                    for zone in self._battle_capture_zone_layout)
                slow_down = contact_ready or inside_target_cap
            if slow_down and not self._native_slow:
                throttle_only = getattr(self.gamepad, "set_throttle", None)
                step_from_hud = getattr(self.gamepad, "set_half_from_hud", None)
                read_order = getattr(self.vision, "read_engine_order", None)
                if callable(read_order) and callable(step_from_hud):
                    # Never saturate an unknown gear or repeatedly tap S on a frozen HUD.
                    attempts = getattr(self, "_native_half_attempts", 0)
                    if now - getattr(self, "_native_half_at", float("-inf")) >= 2.:
                        order = read_order(analysis.image)
                        self._native_half_at = now
                        if order == 2:
                            self._native_slow = True
                            logger.info("原生航线半速车钟回读已确认")
                        elif order is not None and attempts == 0 and step_from_hud(order):
                            self._native_half_attempts = 1
                            logger.info("原生航线仅调车钟：%s → 1/2，等待画面确认", order)
                        elif attempts == 1:
                            logger.warning("半速车钟未确认；保持原生航线，不再补键")
                            self._native_half_attempts = 2
                elif throttle_only is not None:
                    throttle_only(0.5)  # half speed: never STOP or reverse
                    self._native_slow = True
                if self._native_slow:
                    self.movement._contact_slowdown = True
            # A waypoint, a nearby red marker or a cap boundary is not a helm handoff.
            # While native navigation owns the helm, observe without W/S/A/D.
            stalled = self.native_route_watchdog.stalled(
                now, analysis.minimap_player_normalized, analysis.speed_knots,
                cached=analysis.player_pose_cached,
                grace=route_age < float(self.strategy.get("autopilot_start_grace_seconds", 30.0)),
                timeout=float(self.strategy.get("autopilot_confirmed_stall_seconds", 20.0)),
                low_speed=float(self.strategy.get("autopilot_stall_speed_knots", 1.5)),
            )
            if stalled:
                if self._autopilot_stall_since is None:
                    self._autopilot_stall_since = now
                elif now - self._autopilot_stall_since >= max(4.0, float(
                        self.strategy.get("autopilot_stall_takeover_seconds", 10.0))):
                    stalled_for = now - self._autopilot_stall_since
                    target = getattr(self, "opening_autopilot_target_normalized", None)
                    arrived = bool(
                        target is not None
                        and analysis.minimap_player_normalized is not None
                        and math.dist(analysis.minimap_player_normalized,
                                      tuple(target)) <= .04
                    )
                    if arrived:
                        # A stationary ship sitting on its waypoint is an
                        # arrival, not a grounding. Reversing there only
                        # wastes time before the closed-loop handoff.
                        self._autopilot_stall_since = None
                        logger.info(
                            "自动航行已到航点附近（%.1f km）且停船，不倒车，交小地图闭环驾驶",
                            math.dist(analysis.minimap_player_normalized,
                                      tuple(target)) * self.map_span_km,
                        )
                        self.request_autopilot_retry(
                            "自动航线已到达，交小地图闭环驾驶",
                            synchronize_forward=False,
                        )
                        return
                    # The green autopilot indicator can stay visible while the
                    # ship is pinned against terrain.  Back clear instead of
                    # taking the helm: manual throttle cancels the game's own
                    # route, so the waypoint is re-set once the reverse ends.
                    self._autopilot_stall_since = None
                    self._autopilot_reverse_until = now + max(3.0, min(12.0, float(
                        self.strategy.get("autopilot_reverse_escape_seconds", 6.0))))
                    self.gamepad.reverse_escape()
                    self._autopilot_reverse_sent = True
                    self.feedback.reset()
                    self.last_movement_command = None
                    self.last_movement_reason = (
                        "自动航行长时间无位移，倒车脱困后交小地图闭环驾驶"
                    )
                    self._last_movement_mode = "autopilot_reverse"
                    frame_monitor.note_event(self.vision, "autopilot_reverse",
                                             f"stalled={stalled_for:.0f}s speed={analysis.speed_knots}")
                    logger.warning(
                        "自动航行确认卡住 %.0f 秒（速度 %s 节），倒车 %.0f 秒脱困，"
                        "之后交小地图闭环驾驶",
                        stalled_for,
                        analysis.speed_knots,
                        self._autopilot_reverse_until - now,
                    )
                    return
                self.last_movement_command = None
                self.last_movement_reason = (
                    "原生自动航行暂时无位移，持续卡住将倒车脱困"
                )
                self._last_movement_mode = "autopilot_route"
                return
            self._autopilot_stall_since = None
            self.last_movement_command = None
            self.last_movement_reason = "游戏自动航行中（禁止A/D）；" + (
                "确认接敌或进圈，保持半速；原生航线掌舵" if self._native_slow
                else "原生航线掌舵；尚未确认接敌或进圈，保持开局车钟")
            self._last_movement_mode = "autopilot_route"
            return

        if analysis.in_battle and (
            analysis.player_pose_cached or analysis.player_position is None
        ):
            self._release_manual_steering()
            # Cached pixels are not movement evidence. Stop the recovery clock
            # so a capture outage cannot manufacture a stuck-ship diagnosis.
            self.stuck_recovery.cancel()
            self.feedback.reset()
            if self._recovery_waiting_for_pose:
                self.last_movement_command = None
                self.last_movement_reason = "倒船后船位未恢复，保持停车等待重新规划"
                return
            if analysis.player_position is None:
                if self.intervention.poll(self.gamepad, time.monotonic()):
                    self.mark_manual_pause()
                    return
                self.gamepad.set_movement(0.25, 0.0)
                self._record_applied_helm(0.0, time.monotonic())
                self.last_movement_reason = "船位丢失，回中减速等待可靠定位"
            else:
                self.last_movement_reason = "船位暂用缓存，释放模拟舵键，等待重新定位"
            self.last_movement_command = None
            return

        # Failure to find a complete route does not veto an independently
        # proven local water turn. Never use this exception for a straight leg.
        local_detour = bool(
            (analysis.navigation_blocked or self._recovery_waiting_for_pose)
            and self._has_verified_local_turn(analysis)
        )
        self._recovery_waiting_for_pose = False
        if analysis.navigation_blocked and not analysis.torpedoes_incoming and not local_detour:
            if self.intervention.poll(self.gamepad, time.monotonic()):
                self.mark_manual_pause()
                return
            if self._navigation_blocked_since is None:
                self._navigation_blocked_since = now
            elif now - self._navigation_blocked_since >= max(4., float(
                    self.strategy.get("navigation_blocked_fallback_seconds", 10.))):
                self._navigation_blocked_since = now
                self._navigation_blocked_released = True
                self._island_layer_candidates.clear()
                self.island_route_planner.reset()
                self.engagement_route_planner.reset()
                logger.warning("航段持续不通；保留已知岸线并重新采样，不放行直航")
            self.gamepad.set_movement(0., 0.)
            self._record_applied_helm(0., time.monotonic())
            self.stuck_recovery.cancel()
            self.feedback.reset()
            self.last_movement_command = None
            self.last_movement_reason = "未找到连续可通航路线，停车等待地形确认，禁止穿岛直行"
            self._last_movement_mode = "navigation_blocked"
            return
        else:
            self._navigation_blocked_since = None
            self._navigation_blocked_released = False
        enemy_count = analysis.minimap_enemy_count
        command = self.movement.plan(
            SecondaryMovementInput(
                elapsed=max(0.0, now - self.battle_start_time),
                health=analysis.health,
                visible_target=bool(analysis.minimap_enemy_count),
                target_offset_x=None,
                target_distance_km=analysis.target_distance_km,
                minimap_distance=analysis.minimap_distance,
                minimap_distance_km=(
                    analysis.minimap_distance_km
                    if analysis.minimap_distance_km is not None
                    else analysis.target_distance_km
                ),
                minimap_target_bearing=(None if analysis.secondary_route_checked and not analysis.secondary_course
                                       else analysis.minimap_target_bearing),
                secondary_course=analysis.secondary_course,
                map_center_bearing=analysis.map_center_bearing,
                map_center_distance_km=analysis.map_center_distance_km,
                capture_point_bearing=analysis.capture_point_bearing,
                capture_point_distance_km=analysis.capture_point_distance_km,
                inside_capture_point=analysis.inside_capture_point,
                confirmed_cap=analysis.confirmed_cap,
                route_phase=analysis.route_phase,
                route_arrived=analysis.route_arrived,
                enemy_count=enemy_count,
                torpedoes_incoming=analysis.torpedoes_incoming,
                bow_near_shore=analysis.coast_checked and analysis.bow_near_shore,
                island_distance=analysis.island_distance,
                island_avoidance_rudder=analysis.island_avoidance_rudder,
                kinematic_rudder=analysis.kinematic_rudder,
                kinematic_all_paths_blocked=analysis.kinematic_all_paths_blocked,
                kinematic_avoidance_required=(
                    analysis.kinematic_avoidance_required
                ),
                kinematic_collision_time_seconds=(
                    analysis.kinematic_collision_time_seconds
                ),
                kinematic_clearance_km=analysis.kinematic_clearance_km,
                kinematic_target=analysis.kinematic_target,
                generic_fallback=self.generic_center_route_active,
                crossed_center=analysis.fallback_crossed_center,
                yaw_rate=self.yaw_motion.fresh_rate(now),
            )
        )
        if local_detour and not analysis.torpedoes_incoming:
            command = replace(command, mode=MovementMode.AVOID_ISLAND, rudder=analysis.kinematic_rudder,
                              throttle=.5, reason="长航段暂不通，按净空验证结果半速打舵绕行")
        elif command.mode not in {MovementMode.AVOID_ISLAND, MovementMode.EVADE,
                                  MovementMode.SEPARATE, MovementMode.DISENGAGE}:
            trained = self._trained_helm_command(analysis, now)
            if trained is not None and not trained.arrived:
                contact_km = (analysis.minimap_distance_km
                              if analysis.minimap_distance_km is not None
                              else analysis.target_distance_km)
                reach = float(self.ship.get("secondary", {}).get("range", 11.4))
                throttle = min(command.throttle, trained.throttle)
                if contact_km is not None and 0 < contact_km <= reach:
                    throttle = min(throttle, .5)
                command = replace(
                    command,
                    mode=MovementMode.APPROACH if throttle <= .5 else MovementMode.ROUTE_TRANSIT,
                    throttle=throttle,
                    rudder=trained.rudder,
                    reason=trained.reason,
                )
        if not self._recheck_delayed_helm(analysis, command.rudder if command.mode == MovementMode.AVOID_ISLAND else 0.):
            if not self._shore_hold:
                self.last_movement_command = None
                self.last_movement_reason = "战斗画面或航向已变，放弃旧舵令并重新规划"
            return
        safety_override = command.mode in {
            MovementMode.AVOID_ISLAND,
            MovementMode.EVADE,
            MovementMode.SEPARATE,
        }
        yaw_rate = self.yaw_motion.fresh_rate(now)
        braking_turn = bool(
            analysis.kinematic_rudder is not None
            and yaw_rate is not None
            and abs(yaw_rate) >= math.radians(0.5)
            and command.rudder * yaw_rate < 0
        )
        self._sync_manual_helm()
        previous_helm_state = (
            self._last_applied_rudder, self._rudder_commanded_at,
            self._rudder_release_until,
        )
        compensated_rudder = self._latency_compensated_rudder(
            command.rudder,
            now,
            safety_override=safety_override or braking_turn,
        )
        planned_helm_state = (
            self._last_applied_rudder, self._rudder_commanded_at,
            self._rudder_release_until,
        )
        (self._last_applied_rudder, self._rudder_commanded_at,
         self._rudder_release_until) = previous_helm_state
        if compensated_rudder != command.rudder:
            command = replace(command, rudder=compensated_rudder)
        previous_movement_reason = self.last_movement_reason
        self.last_movement_command = command
        self.last_movement_reason = command.reason
        recovery_blocked = command.mode in {
            MovementMode.EVADE,
            MovementMode.SEPARATE,
        }
        if recovery_blocked:
            self.stuck_recovery.cancel()
            recovery = None
        else:
            # Island avoidance and stuck recovery cooperate: sustained low speed
            # overrides the ordinary attempt to steer around terrain and
            # is allowed to escalate that ordinary avoidance into a bounded
            # reverse escape. Cancelling recovery for AVOID_ISLAND made the
            # exact collision state impossible to detect.
            recovery = self.stuck_recovery.update(
                now,
                analysis.player_position,
                command.throttle,
                escape_rudder=analysis.island_avoidance_rudder,
                speed_knots=analysis.speed_knots,
            )
        if recovery is not None:
            self._apply_recovery(recovery, now)
            return

        forced_turn = self.stuck_recovery.forced_turn(now)
        if (forced_turn and not safety_override and not analysis.kinematic_avoidance_required
                and self._has_verified_local_turn(analysis)
                and forced_turn * analysis.kinematic_rudder > 0):
            command = replace(
                command,
                rudder=analysis.kinematic_rudder,
                reason=(
                    f"{command.reason}；同一位置重复脱困，"
                    f"强制向{'右' if forced_turn > 0 else '左'}换向"
                ),
            )

        if self.intervention.poll(self.gamepad, time.monotonic()):
            self.mark_manual_pause()
            return
        throttle = command.throttle
        # A/D fallback must never sit at STOP for a plain steer command; the
        # user rule is a 1/2 floor while under automation (real stops use the
        # explicit shore/recovery paths).
        if throttle > 0 and throttle < .5:
            throttle = .5
            command = replace(command, throttle=throttle)
        self.gamepad.set_movement(throttle, command.rudder)
        self.last_movement_command = command
        self.last_movement_reason = command.reason
        if analysis.frame_observed_at is not None:
            latency_ms = max(0.0, (time.monotonic() - analysis.frame_observed_at) * 1000.0)
            self._command_latency_samples.append(latency_ms)
            logger.info(
                "[时延] OCR帧→舵令 %.0fms（油门挡 %d 舵 %+.1f）",
                latency_ms, self.gamepad._throttle_notch if hasattr(self.gamepad, "_throttle_notch") else -9,
                command.rudder,
            )
            if len(self._command_latency_samples) == self._command_latency_samples.maxlen:
                values = list(self._command_latency_samples)
                logger.info(
                    "[时延汇总] n=%d avg=%.0fms max=%.0fms",
                    len(values), sum(values) / len(values), max(values),
                )
        (self._last_applied_rudder, self._rudder_commanded_at,
         self._rudder_release_until) = planned_helm_state
        if self._sync_manual_helm() is None:
            self.helm_model.command(command.rudder, time.monotonic())
        if (
            command.throttle >= 0.95
            and not self.movement_verified
            and now - self._last_full_speed_reassert >= 8.
            and not safety_override and not self.stuck_recovery.forced_turn(now)
            and not analysis.bow_near_shore
            and getattr(self.vision, "read_engine_order", lambda _: None)(analysis.image) in (0, 1, 2, 3)
        ):
            reassert = getattr(self.gamepad, "reassert_full_speed", None)
            if reassert is not None:
                reassert()
                self._last_full_speed_reassert = now
        self._movement_feedback_update(
            now, analysis.player_position, command.throttle
        )
        recovery_started = bool(
            "舰首背离中央点" in command.reason
            and "舰首背离中央点" not in previous_movement_reason
        )
        if command.mode != self._last_movement_mode or recovery_started:
            logger.info(
                "[SYSTEM] 移动状态: %s | 推力=%.2f 舵角=%.2f | %s",
                command.mode.value,
                command.throttle,
                command.rudder,
                command.reason,
            )
            self._last_movement_mode = command.mode

        # Check again after the movement dispatch. A keyboard press that
        # happened during this frame must block lock/fire/R/T/smoke commands;
        # it must not wait for the next 300 ms control frame.
        if self.intervention.poll(self.gamepad, time.monotonic()):
            self.mark_manual_pause()
            return

        # Target-lock input is intentionally deferred until movement is proven;
        # the opening priority is to get underway and reach the capture point.
        if analysis.visible_target and self.movement_verified:
            self._engage_visible_enemy(analysis, now)

        # Selecting slot 3 does not launch torpedoes. Blind selection also
        # redirects subsequent main-gun clicks into the torpedo launcher.
        # Resume automatic selection only when launcher readiness, target
        # motion, firing arc and post-launch HUD feedback are available.

    def _observe_survival_hazards(self, image, analysis, observed_at):
        previous_at = getattr(self, "_survival_last_frame_at", float("-inf"))
        if not analysis.in_battle or observed_at - previous_at > 8.0:
            self._fire_samples.clear()
            self._flood_samples.clear()
            self._flood_status_samples.clear()
        self._survival_last_frame_at = observed_at
        if not analysis.in_battle:
            return
        # Decompose the fire HUD into its two anchors for diagnostics only
        # when the vision adapter uses the stock detector wholesale;
        # subclasses that override either hook (tests, custom adapters) must
        # keep their own semantics.
        fire_bits = getattr(type(self.vision), "fire_anchor_bits", None)
        on_fire = getattr(type(self.vision), "is_on_fire", None)
        stock_bits = getattr(Vision, "fire_anchor_bits", None)
        stock_fire = getattr(Vision, "is_on_fire", None)
        if fire_bits is stock_bits and on_fire is stock_fire:
            dial_anchor, ship_anchor = fire_bits(self.vision, image)
            self._last_fire_anchors = (bool(dial_anchor), bool(ship_anchor))
            self._last_fire_status_anchor = bool(
                self.vision.fire_status_icon_visible(image)
            )
        else:
            # Lightweight adapters may only expose the combined detector.
            fire_detector = getattr(self.vision, "is_on_fire", None)
            combined = bool(callable(fire_detector) and fire_detector(image))
            self._last_fire_anchors = (combined, combined)
            self._last_fire_status_anchor = combined
        # A dial-only orange droplet is not sufficient in live frames: HUD
        # decorations have repeatedly produced that exact false positive at
        # full health. Require both independent anchors before spending R.
        self._fire_samples.append(
            bool(
                self._last_fire_status_anchor
                or all(self._last_fire_anchors)
            )
        )
        analysis.on_fire = (
            len(self._fire_samples) == self._fire_samples.maxlen
            and all(self._fire_samples)
        )
        flooding_detector = getattr(self.vision, "is_flooding", None)
        flood_status_detector = getattr(self.vision, "flooding_status_icon_visible", None)
        self._last_flood_status_anchor = bool(
            getattr(type(self.vision), "is_flooding", None) is Vision.is_flooding
            and callable(flood_status_detector)
            and flood_status_detector(image)
        )
        self._flood_status_samples.append(self._last_flood_status_anchor)
        self._flood_samples.append(
            bool(flooding_detector is not None and flooding_detector(image))
        )
        # A verified damage timer plus its independent ship-status icon can
        # act after two frames, including before the first HP tick. The older
        # blue-shape detector still requires four of five frames and HP loss.
        analysis.flooding = bool(
            (
                len(self._flood_status_samples) == self._flood_status_samples.maxlen
                and all(self._flood_status_samples)
            )
            or (
                len(self._flood_samples) == self._flood_samples.maxlen
                and sum(self._flood_samples) >= 4
                and self._health_ocr_valid
                and 0.0 < self._cached_health < 0.995
            )
        )
        if self._health_ocr_valid and self._cached_health <= 0.0:
            # Sunk ships can retain orange wreck/HP decoration in the status
            # ROIs. Death is authoritative and suppresses hazard reporting as
            # well as every input command.
            analysis.on_fire = False
            analysis.flooding = False

    def _check_survival_frame(self, frame, health, observed_at=None) -> bool:
        """Service R from an already classified, fresh live battle capture.

        Long torpedo aiming loops already read HP to prove the ship is alive.
        Reuse that observation rather than blocking survival for the whole aim
        or running numeric OCR twice on the same captured frame.
        """
        now = time.monotonic()
        observed_at = now if observed_at is None else observed_at
        if (not 0 <= now - observed_at <= 4.0 or health is None
                or not math.isfinite(health) or not 0 < health <= 1):
            return False
        if self.intervention.poll(self.gamepad, now):
            self.mark_manual_pause()
            return False
        self._health_loss_tracker.observe(health, observed_at)
        if self._health_ocr_valid and abs(health - self._cached_health) >= .08:
            self._record_health_transition(frame, float(health), observed_at, {}, defer=True)
        self._cached_health = float(health)
        self._health_ocr_valid = True
        self._health_observed_at = observed_at
        self._last_health_ocr_attempt_at = observed_at
        height, width = frame.shape[:2]
        analysis = BattleAnalysis(
            image=frame, width=width, height=height, in_battle=True,
            health=float(health), health_recognized=True,
        )
        self._observe_survival_hazards(frame, analysis, observed_at)
        return self._execute_damage_control(analysis, now)

    def _execute_survival_consumables(
        self, analysis: BattleAnalysis, now: float
    ) -> bool:
        """Dispatch R/T/smoke even while native autopilot owns steering."""
        if not analysis.in_battle or analysis.ended:
            return True
        if not self._execute_damage_control(analysis, now):
            return False

        other_cooldown = float(
            self.strategy.get(
                "other_consumable_cooldown_seconds",
                self.strategy.get("heal_cooldown_seconds", 30.0),
            )
        )
        consumable_cycle = getattr(self.gamepad, "use_other_consumables", None)
        fallback_heal = getattr(self.gamepad, "heal", None)
        other_health_threshold = min(
            0.99,
            max(
                0.01,
                float(
                    self.strategy.get(
                        "other_consumable_health_threshold",
                        0.80,
                    )
                ),
            ),
        )
        if (
            analysis.health_recognized
            and 0 < analysis.health <= other_health_threshold
            and now - self.last_heal >= other_cooldown
            and (consumable_cycle is not None or fallback_heal is not None)
        ):
            if self.intervention.poll(self.gamepad, time.monotonic()):
                self.mark_manual_pause()
                return False
            if consumable_cycle is not None:
                consumable_cycle()
            else:
                fallback_heal()
            self.last_heal = now
            self.heal_used += 1
            logger.info(
                "生命值 %.0f%%（阈值 %.0f%%），尝试其他消耗品 T/U/Y；%.0f 秒后可再次尝试",
                analysis.health * 100,
                other_health_threshold * 100,
                other_cooldown,
            )

        smoke_threshold = float(self.strategy.get("smoke_threshold", 0.5))
        if (
            self.ship.get("has_smoke")
            and self.strategy.get("auto_smoke", False)
            and not self.smoke_used
            and analysis.health_recognized
            and 0 < analysis.health < smoke_threshold
            and hasattr(self.gamepad, "smoke")
        ):
            if self.intervention.poll(self.gamepad, time.monotonic()):
                self.mark_manual_pause()
                return False
            self.gamepad.smoke()
            self.smoke_used = True
            logger.info(
                "那不勒斯使用 4 号位烟雾 (HP: %.0f%%)",
                analysis.health * 100,
            )
        return True

    def _execute_damage_control(self, analysis, now) -> bool:
        if (not analysis.in_battle or analysis.ended
                or (analysis.health_recognized and analysis.health <= 0)):
            return True
        # A sent key does not prove that the game activated R. The game owns
        # its actual cooldown; retry only while fresh damage/hazard evidence
        # remains, instead of assuming one key press succeeded for 80 seconds.
        retry_seconds = max(1.0, float(
            self.strategy.get("damage_control_retry_seconds", 3.0)
        ))
        burst_damage = self._health_loss_tracker.burst_loss(
            now,
            minimum_loss=float(self.strategy.get("damage_control_burst_threshold", 0.08)),
            window_seconds=float(self.strategy.get("damage_control_burst_window_seconds", 8.0)),
        )
        sustained_damage = self._health_loss_tracker.sustained_loss(
            now,
            minimum_loss=float(self.strategy.get("damage_control_sustained_threshold", 0.003)),
            window_seconds=float(self.strategy.get("damage_control_sustained_window_seconds", 8.0)),
        )
        if (
            (analysis.on_fire or analysis.flooding or burst_damage or sustained_damage)
            and not (analysis.health_recognized and analysis.health <= 0)
            and now - self.last_damage_control >= retry_seconds
            and now - self._last_damage_control_attempt >= retry_seconds
            and hasattr(self.gamepad, "damage_control")
        ):
            if self.intervention.poll(self.gamepad, time.monotonic()):
                self.mark_manual_pause()
                return False
            self._last_damage_control_attempt = now
            try:
                dispatched = self.gamepad.damage_control()
            except (RuntimeError, OSError):
                logger.warning("R 损管输入未完成，保留受损证据，稍后重新尝试", exc_info=True)
                return False
            if dispatched is False:
                logger.warning("R 损管输入未发送，保留受损证据，稍后重新尝试")
                return False
            self.last_damage_control = max(now, time.monotonic())
            self._health_loss_tracker.reset()
            logger.info(
                "检测到%s，尝试 R 损害管制",
                "着火/漏水"
                if analysis.on_fire and analysis.flooding
                else "着火"
                if analysis.on_fire
                else "漏水"
                if analysis.flooding
                else "短时间大幅掉血（新鲜血量复核通过）"
                if burst_damage
                else "持续掉血（新鲜血量累计下降达到阈值）",
            )

        return True

    def _engage_visible_enemy(self, analysis: BattleAnalysis, now: float):
        # No implemented secondary-target selection exists. In particular X
        # is not a secondary designation command; never dispatch it here.
        return

    def _reset_torpedo_acquisition(self, *, preserve_budget=False):
        self._torpedo_acquisition_samples = deque(maxlen=3)
        self._torpedo_acquisition_last_sample = None
        if not preserve_budget:
            self._torpedo_acquisition_moves = 0
            self._torpedo_acquisition_step = 0
            self._torpedo_acquisition_started_at = None
            self._torpedo_acquisition_retry_at = float("-inf")
            self._torpedo_acquisition_attempt = 0
            self._torpedo_acquisition_trace = None

    def _record_target_acquisition_frame(self, frame, phase, **details):
        try:
            if getattr(self, "_torpedo_acquisition_trace", None) is None:
                self._torpedo_acquisition_trace = BlockageTrace(
                    "E:/aimemo/docs/screenshots/wows_torpedoes", "target_acquisition",
                    maximum=60, interval=5.0, lossless=True,
                )
            self._torpedo_acquisition_trace.record(
                frame, state="battle", action="target_acquisition",
                attempt=details.pop("attempt", getattr(self, "_torpedo_acquisition_moves", 0)),
                phase=phase, details=details,
            )
        except Exception:
            logger.debug("鱼雷搜索视角诊断截图暂不可写", exc_info=True)

    def _finish_torpedo_acquisition(self, frame, reason, now):
        if getattr(self, "_torpedo_acquisition_started_at", None) is None:
            return
        self._record_target_acquisition_frame(frame, "result", cancel_reason=reason,
            scan_step=self._torpedo_acquisition_step,
            round_moves=self._torpedo_acquisition_moves)
        self.events.publish("torpedo.target_acquisition", phase="result", reason=reason,
                            round_moves=self._torpedo_acquisition_moves)
        self._torpedo_acquisition_started_at = None
        self._torpedo_acquisition_step = 0
        self._torpedo_acquisition_retry_at = max(now, time.monotonic()) + 10.0
        self._torpedo_acquisition_samples.clear()

    def _fresh_torpedo_acquisition_contact(self, frame, analysis, minimum, maximum):
        """Match the same close red contact without any cached player pose."""
        minimap = self.vision.find_minimap(frame)
        if minimap is None:
            return None
        pose = self.vision.find_player_pose_on_minimap(minimap)
        if pose is None:
            return None
        height, width = minimap.shape[:2]
        player = (pose.position[0] / width, pose.position[1] / height)
        if (not all(math.isfinite(value) and 0 <= value <= 1 for value in player)
                or math.dist(player, analysis.minimap_player_normalized) > .035
                or not all(math.isfinite(value) for value in pose.heading)
                or not .5 <= math.hypot(*pose.heading) <= 1.5):
            return None
        enemies, _ = self.vision.analyze_minimap(minimap)
        if not 0 < len(enemies) <= 16:
            return None
        zones = list(getattr(self, "_battle_capture_zone_layout", ()))
        zones.extend(analysis.capture_zones)
        contacts = [(point[0] / width, point[1] / height) for point in enemies]
        contacts = [point for point in contacts if all(
            math.isfinite(value) and 0 <= value <= 1 for value in point) and not any(
                math.dist(point, zone["position"]) <= .024
                for zone in zones if zone.get("position") is not None)]
        nearby = [point for point in contacts
                  if math.dist(point, analysis.nearest_enemy_normalized) <= .035]
        if len(nearby) != 1:
            return None
        distance = self._minimap_pixels_to_km(minimap,
            math.dist(pose.position, (nearby[0][0] * width, nearby[0][1] * height)))
        return nearby[0] if math.isfinite(distance) and minimum <= distance <= maximum else None

    def _acquire_torpedo_target(self, analysis: BattleAnalysis, now: float):
        """Take at most one guarded camera step; minimap range never permits fire.

        There is no calibrated camera yaw sensor. This is a deliberately limited
        horizontal search, not a conversion from the ship's heading to camera
        angle. Any real viewport marker immediately hands control back to the
        normal target/OCR/green-arc/white-lead firing gates.
        """
        if not self._torpedo_enabled():
            return False
        if not hasattr(self, "_torpedo_acquisition_samples"):
            self._reset_torpedo_acquisition()
        if (analysis.visible_target or analysis.target_viewport_point is not None
                or (analysis.enemy_source == "viewport" and analysis.enemies)):
            self._finish_torpedo_acquisition(analysis.image, "viewport_target_visible", now)
            self._torpedo_acquisition_samples.clear()
            return False
        maximum = min(6.0, max(.3, float(self.strategy.get("torpedo_close_distance_km", 6.0))))
        if self.ship.get("has_torpedoes") and self.ship.get("torpedo", {}).get("range"):
            maximum = min(maximum, float(self.ship["torpedo"]["range"]))
        minimum = max(.15, float(self.strategy.get("torpedo_min_distance_km", .25)))
        contact, player = analysis.nearest_enemy_normalized, analysis.minimap_player_normalized
        distance = analysis.minimap_distance_km
        eligible = bool(self.strategy.get("torpedo_camera_acquisition", True)
            and analysis.in_battle and not analysis.ended
            and not getattr(self, "_torpedo_restore_pending", False)
            and not analysis.player_pose_cached and player is not None and contact is not None
            and distance is not None and math.isfinite(distance) and minimum <= distance <= maximum
            and analysis.health_recognized and analysis.health is not None
            and math.isfinite(analysis.health) and 0 < analysis.health <= 1
            and all(math.isfinite(value) and 0 <= value <= 1 for value in (*player, *contact))
            and any(item.get("kind") == "enemy" and item.get("position") is not None
                    and math.dist(item["position"], contact) <= .01
                    for item in analysis.minimap_contacts)
            and callable(getattr(self.gamepad, "aim_relative", None)))
        if not eligible:
            self._finish_torpedo_acquisition(analysis.image, "close_contact_unconfirmed", now)
            self._torpedo_acquisition_samples.clear()
            self._torpedo_acquisition_last_sample = None
            return False
        previous = self._torpedo_acquisition_last_sample
        if (previous is None or not 0 < now - previous[0] <= 8.0
                or math.dist(previous[1], contact) > .025
                or math.dist(previous[2], player) > .025):
            self._torpedo_acquisition_samples.clear()
        self._torpedo_acquisition_last_sample = (now, contact, player)
        self._torpedo_acquisition_samples.append(True)
        if (len(self._torpedo_acquisition_samples) < 3 or self._torpedo_acquisition_moves >= 24
                or now < self._torpedo_acquisition_retry_at):
            return False
        started = self._torpedo_acquisition_started_at
        if started is not None and (self._torpedo_acquisition_step >= 8 or now - started >= 30.0):
            self._finish_torpedo_acquisition(analysis.image, "scan_budget_exhausted", now)
            return False
        if self._torpedo_paused():
            self._finish_torpedo_acquisition(None, "intervention", now)
            self._torpedo_acquisition_samples.clear()
            return False
        if started is None:
            self._torpedo_acquisition_started_at = now
            self._torpedo_acquisition_attempt += 1
        size = (analysis.width, analysis.height)
        # Include recognition and evidence writing in the input deadline.
        deadline = time.monotonic() + 4.0
        frame = None
        try:
            frame = self._torpedo_frame(size)
            if frame is None:
                self._finish_torpedo_acquisition(getattr(self, "_torpedo_observed_frame", None),
                    getattr(self, "_torpedo_frame_reject_reason", None) or "capture_failed", now)
                return False
            veto = self._torpedo_navigation_veto(frame, analysis)
            if veto:
                self._finish_torpedo_acquisition(frame, veto, now)
                return True
            if self.vision.find_enemies_in_viewport(frame):
                self._finish_torpedo_acquisition(frame, "viewport_target_visible", now)
                # This tick's earlier empty viewport is obsolete, even though
                # no movement was needed. Let the next analysis adopt its track.
                return True
            if self._fresh_torpedo_acquisition_contact(frame, analysis, minimum, maximum) is None:
                self._finish_torpedo_acquisition(frame, "fresh_contact_unconfirmed", now)
                return False
            if detect_torpedo_weapon(frame, getattr(self.distance_reader, "backend", None)) is not True:
                self._finish_torpedo_acquisition(frame, "capability_not_confirmed", now)
                return False
            dx = min(240, max(40, round(analysis.width * .10)))
            # Search one side, return through it and cover the opposite side.
            # Do not mistake the minimap ship bearing for the current camera yaw.
            if self._torpedo_acquisition_moves >= 8:
                dx = -dx
            self._record_target_acquisition_frame(frame, "before", dx=dx,
                minimap_distance_km=distance, contact=contact,
                attempt=self._torpedo_acquisition_moves + 1)
            if not self._torpedo_input_allowed(size, deadline):
                self._finish_torpedo_acquisition(frame, "input_guard_rejected", now)
                return False
            # Count dispatch attempts too: an uncertain adapter ACK must never
            # buy another camera movement after pause/resume.
            self._torpedo_acquisition_moves += 1
            self._torpedo_acquisition_step += 1
            moved = self.gamepad.aim_relative(dx, 0)
            self.events.publish("torpedo.target_acquisition", phase="step", dx=dx,
                round_moves=self._torpedo_acquisition_moves, input_accepted=moved is not False)
            logger.info("鱼雷搜索视角：相对移动 %s，单次第 %s/8 步，本局 %s/24 步",
                        dx, self._torpedo_acquisition_step, self._torpedo_acquisition_moves)
            if moved is False:
                self._finish_torpedo_acquisition(frame, "camera_input_rejected", time.monotonic())
                return True
            after = self._torpedo_frame(size)
            if after is None:
                self._finish_torpedo_acquisition(getattr(self, "_torpedo_observed_frame", None),
                    getattr(self, "_torpedo_frame_reject_reason", None) or "capture_failed", time.monotonic())
            else:
                self._record_target_acquisition_frame(after, "after", dx=dx,
                    round_moves=self._torpedo_acquisition_moves)
                if self.vision.find_enemies_in_viewport(after):
                    self._finish_torpedo_acquisition(after, "viewport_target_visible", time.monotonic())
                elif self._torpedo_acquisition_moves >= 24 or self._torpedo_acquisition_step >= 8:
                    self._finish_torpedo_acquisition(after, "scan_budget_exhausted", time.monotonic())
            return True
        except Exception:
            self._finish_torpedo_acquisition(frame, "recognition_failed", time.monotonic())
            logger.debug("鱼雷搜索视角识别失败，保留现有航线", exc_info=True)
            # Capture/recognition failure after a possible input also invalidates
            # this tick; sending no further controls is the conservative choice.
            return True

    def _torpedo_paused(self):
        if self.intervention.poll(self.gamepad, time.monotonic()):
            self.mark_manual_pause()
            return True
        return self._intervention_command_paused()

    def _intervention_command_paused(self) -> bool:
        check = getattr(self.intervention, "command_generation_paused", None)
        if not callable(check):
            return False
        try:
            return bool(check(controller=getattr(self, "gamepad", None)))
        except TypeError:
            return bool(check())

    def _torpedo_enabled(self):
        return (self.strategy.get("auto_torpedo", True)
                and self.ship.get("slot_three_role") != "manual_secondary")

    def _torpedo_frame(self, size=None):
        """Capture anew and reject menus, sunk ships and resized clients."""
        self._torpedo_frame_reject_reason = "intervention"
        if self._torpedo_paused():
            return None
        flush_health = getattr(self, "_flush_health_transition_evidence", None)
        if callable(flush_health):
            flush_health()
        if self._torpedo_paused():
            return None
        self._torpedo_frame_reject_reason = "capture_failed"
        frame = self.vision.grab(self.hwnd, allow_stale=True)
        self._torpedo_frame_captured_at = time.monotonic()
        self._torpedo_observed_frame = frame
        if getattr(getattr(self.vision, "last_frame_quality", None), "reason", None) == "capture_stale":
            self._torpedo_frame_reject_reason = "capture_stale"
            return None
        height, width = frame.shape[:2]
        if size is not None and (width, height) != size:
            self._torpedo_frame_reject_reason = "capture_size_changed"
            return None
        classifier = getattr(self, "runtime_screen_classifier", self.vision.classify_screen)
        if classifier(frame) != ScreenState.BATTLE:
            self._torpedo_frame_reject_reason = "battle_frame_unconfirmed"
            return None
        rect = get_client_rect(self.hwnd)
        if (rect["width"], rect["height"]) != (width, height):
            self._torpedo_frame_reject_reason = "client_size_changed"
            return None
        reader = getattr(self.vision, "read_health_fraction", None)
        if reader is None:
            self._torpedo_frame_reject_reason = "health_reader_missing"
            return None
        health = reader(frame, getattr(self.distance_reader, "backend", None))
        if health is None or not math.isfinite(health) or not 0 < health <= 1:
            self._torpedo_frame_reject_reason = "alive_health_unconfirmed"
            return None
        survival_check = getattr(self, "_check_survival_frame", None)
        if (callable(survival_check) and survival_check(
                frame, health, observed_at=self._torpedo_frame_captured_at) is False):
            self._torpedo_frame_reject_reason = "survival_input_cancelled"
            return None
        if self._torpedo_paused():
            self._torpedo_frame_reject_reason = "intervention"
            return None
        self._torpedo_frame_reject_reason = None
        return frame

    def _torpedo_target(self, frame, previous, analysis, minimum, maximum):
        """Associate fresh viewport and distance evidence with this close target."""
        self._torpedo_target_reject_reason = "viewport_target_missing_or_ambiguous"
        points = self.vision.find_enemies_in_viewport(frame)
        if not points or len(points) > 8:
            return None
        nearby = sorted(points, key=lambda point: math.dist(point, previous))
        point = nearby[0]
        if (abs(point[0] - previous[0]) > analysis.width * .14
                or abs(point[1] - previous[1]) > analysis.height * .09):
            self._torpedo_target_reject_reason = "viewport_target_moved"
            return None
        # A camera pan must not silently adopt an overlapping enemy label.
        if len(nearby) > 1 and (
            math.dist(nearby[1], previous) - math.dist(point, previous)
            < max(12, analysis.width * .025)
        ):
            self._torpedo_target_reject_reason = "viewport_target_ambiguous"
            return None
        observation = self.distance_reader.read(frame, point, analysis.target_track_id)
        if observation is None or not observation.accepted:
            self._torpedo_target_reject_reason = (getattr(observation, "reject_reason", None)
                                                  or "target_distance_unconfirmed")
            return None
        if getattr(observation, "target_track_id", analysis.target_track_id) != analysis.target_track_id:
            self._torpedo_target_reject_reason = "target_track_changed"
            return None
        distance = observation.value_km
        if not math.isfinite(distance) or not minimum <= distance <= maximum:
            self._torpedo_target_reject_reason = "target_outside_torpedo_range"
            return None
        if (not math.isfinite(observation.confidence)
                or observation.confidence < float(self.strategy.get("distance_ocr_min_confidence", .78))):
            self._torpedo_target_reject_reason = "target_distance_low_confidence"
            return None
        previous_distance = getattr(self, "_torpedo_fresh_distance", None)
        if previous_distance is not None and abs(distance - previous_distance) > .6:
            self._torpedo_target_reject_reason = "target_distance_changed"
            return None
        self._torpedo_fresh_distance = distance
        self._torpedo_target_reject_reason = None
        return point, distance

    def _torpedo_frame_fresh(self):
        now = time.monotonic()
        maximum_age = min(6.0, max(1.0, float(
            self.strategy.get("torpedo_input_max_frame_age_seconds", 4.0))))
        return now - getattr(self, "_torpedo_frame_captured_at", now) <= maximum_age

    def _torpedo_input_allowed(self, size, deadline):
        if time.monotonic() > deadline or not self._torpedo_frame_fresh() or self._torpedo_paused():
            return False
        rect = get_client_rect(self.hwnd)
        return (rect["width"], rect["height"]) == size

    def _record_torpedo_frame(self, frame, phase, **details):
        """Bound evidence per battle while preserving the latest attempt pair."""
        try:
            if self._torpedo_trace is None:
                self._torpedo_trace = BlockageTrace(
                    "E:/aimemo/docs/screenshots/wows_torpedoes", "torpedo",
                    maximum=60, interval=.15, lossless=True,
                )
            self._torpedo_trace.record(
                frame, state="battle", action="torpedo_aim",
                attempt=round(self._last_torpedo_attempt * 1000), phase=phase,
                details=details,
            )
        except Exception:
            logger.debug("鱼雷诊断截图暂不可写", exc_info=True)

    def _record_torpedo_preparation_skip(self, frame, analysis, reason, **details):
        """Make a real close candidate's pre-switch rejection reviewable."""
        metadata = {"preparing": True, "cancel_reason": reason,
                    "target": analysis.target_viewport_point,
                    "target_track_id": analysis.target_track_id,
                    "distance_km": analysis.target_distance_km, **details}
        self._record_torpedo_frame(frame, "result", **metadata)
        self.events.publish("torpedo.preparation_skipped", reason=reason,
                            target_track_id=analysis.target_track_id,
                            target_distance_km=analysis.target_distance_km)
        logger.info("鱼雷预备检查跳过：%s（候选距离 %.1fkm）", reason, analysis.target_distance_km)

    def _restore_torpedo_guns(self):
        if not getattr(self, "_torpedo_restore_pending", False):
            return True
        if time.monotonic() - getattr(self, "_torpedo_restore_attempt_at", float("-inf")) < 1.0:
            return False
        # Do not restore during user takeover or send a weapon key to results.
        try:
            frame = self._torpedo_frame()
            if frame is None or self._torpedo_paused():
                return False
            self._torpedo_restore_attempt_at = time.monotonic()
            if self.gamepad.main_gun() is False:
                return False
            time.sleep(.15)
            after = self._torpedo_frame((frame.shape[1], frame.shape[0]))
            if after is None:
                return False
            selected = detect_main_gun_selected(after, getattr(self.distance_reader, "backend", None))
            self._record_torpedo_frame(after, "after", restoring_guns=True,
                                       main_gun_selected=selected)
            if selected is True:
                self._torpedo_restore_pending = False
                return True
        except Exception:
            logger.debug("恢复主炮尚未确认，下次新鲜战斗画面再试", exc_info=True)
        return False

    def _read_torpedo_receipt(self, frame, prefire):
        """Read the selected slot only; no target search, aiming or input."""
        backend = getattr(self.distance_reader, "backend", None)
        try:
            current = inspect_torpedo_hud(frame, frame, None, backend)
            if (current.weapon_is_torpedo is True and current.selected
                    and (current.cooldown_seconds or 0) > 0):
                return current.cooldown_seconds
            return confirm_torpedo_reload(frame, prefire, backend)
        except Exception:
            logger.debug("鱼雷装填回执不可读，保留未确认状态", exc_info=True)
            return None

    def _poll_torpedo_receipt(self, analysis):
        """At most one read per new combat tick; the helm can keep working."""
        pending = self._torpedo_receipt
        stamp = analysis.frame_observed_at
        now = time.monotonic()
        if self._torpedo_paused():
            return
        reason = None
        if now >= pending.deadline:
            reason = "reload_feedback_timeout"
        elif ((analysis.width, analysis.height) != pending.size or not analysis.in_battle
              or analysis.ended or not analysis.health_recognized or analysis.health is None
              or not (0 < analysis.health <= 1)):
            reason = "receipt_scene_changed"
        elif (stamp is None or stamp <= pending.last_frame_at
              or getattr(getattr(self.vision, "last_frame_quality", None), "reason", None) == "capture_stale"):
            return
        else:
            cooldown = self._read_torpedo_receipt(analysis.image, pending.prefire)
            confirmed = (cooldown or 0) > 0
            self._record_torpedo_frame(analysis.image, "after", fired=True, confirmed=confirmed,
                                       cooldown=cooldown, deferred=True)
            if confirmed:
                self.events.publish("torpedo.launch_confirmed", cooldown_seconds=cooldown)
            elif pending.remaining > 1:
                self._torpedo_receipt = replace(pending, last_frame_at=stamp, remaining=pending.remaining - 1)
                return
            else:
                reason = "reload_feedback_missing"
        if reason:
            self.events.publish("torpedo.launch_unconfirmed", reason=reason)
            self._last_torpedo_attempt = now  # no immediate retry of an uncertain click
        self._torpedo_receipt = None

    def _try_torpedo_attack(self, analysis: BattleAnalysis, now: float):
        if getattr(self, "_torpedo_receipt", None) is not None:
            self._poll_torpedo_receipt(analysis)
            return
        if getattr(self, "_torpedo_restore_pending", False):
            self._restore_torpedo_guns()
            return
        if not self._torpedo_enabled():
            return
        torpedo_config = self.ship.get("torpedo", {})
        maximum = min(6.0, max(.3, float(self.strategy.get("torpedo_close_distance_km", 6.0))))
        # Only known ship data constrains range; custom profiles do not borrow
        # Pommern's torpedo characteristics. Actual slot-3 evidence is required.
        if self.ship.get("has_torpedoes") and torpedo_config.get("range"):
            maximum = min(maximum, float(torpedo_config["range"]))
        minimum = max(.15, float(self.strategy.get("torpedo_min_distance_km", .25)))
        distance = analysis.target_distance_km
        if not (analysis.in_battle and distance is not None
                and math.isfinite(distance) and minimum <= distance <= maximum):
            return
        if (now - self._last_torpedo_release < 3.0
                or now - self._last_torpedo_attempt < max(3.0, float(self.strategy.get("torpedo_retry_seconds", 8.0)))):
            return
        self._last_torpedo_attempt = now
        if not (analysis.visible_target and analysis.target_track_id
                and analysis.target_viewport_point is not None and analysis.enemies):
            self._record_torpedo_preparation_skip(analysis.image, analysis, "viewport_track_unconfirmed")
            return
        if (not math.isfinite(analysis.distance_confidence)
                or analysis.distance_confidence < float(self.strategy.get("distance_ocr_min_confidence", .78))):
            self._record_torpedo_preparation_skip(analysis.image, analysis, "target_distance_low_confidence")
            return
        if analysis.health_recognized and analysis.health <= 0:
            self._record_torpedo_preparation_skip(analysis.image, analysis, "alive_health_unconfirmed")
            return
        # The navigation minimap contact is not associated with this viewport
        # track. Only fresh, accepted OCR of this same track can confirm range.
        if not all(callable(getattr(self.gamepad, method, None)) for method in (
            "torpedo", "main_gun", "aim_relative", "fire_torpedo", "lock",
        )):
            self._record_torpedo_preparation_skip(analysis.image, analysis, "input_methods_unavailable")
            return
        target = analysis.target_viewport_point
        # Match the geometry detector's supported domain. An edge label such
        # as x=.944 is visible but supplies no supported lead/aim geometry.
        if not (.10 * analysis.width < target[0] < .90 * analysis.width
                and .18 * analysis.height < target[1] < .87 * analysis.height):
            self._record_torpedo_preparation_skip(
                analysis.image, analysis, "target_outside_aim_region",
                supported_region=(.10, .18, .90, .87))
            return
        if self._torpedo_paused():
            self._record_torpedo_preparation_skip(analysis.image, analysis, "intervention")
            return

        backend = getattr(self.distance_reader, "backend", None)
        size = (analysis.width, analysis.height)
        before = None
        last_frame = None
        fired = False
        # Lossless PNG encoding can consume the remaining input freshness of
        # an otherwise valid HUD frame. Encode a previous observation before
        # capturing the next one, or after the final fire/restore inputs.
        diagnostic_frames = []

        def record(frame, phase, **details):
            diagnostic_frames.append((frame, phase, details))

        def flush_records():
            # Survival has already consumed each captured HP observation in
            # _torpedo_frame. Re-feeding that same image here would counterfeit
            # independent hazard samples. Poll takeover before this disk work
            # and let the next new capture provide the next survival sample.
            paused = bool(diagnostic_frames) and self._torpedo_paused()
            for evidence_frame, phase, details in diagnostic_frames:
                self._record_torpedo_frame(evidence_frame, phase, **details)
            diagnostic_frames.clear()
            return not paused

        # The asynchronous median triggers a check, never authorizes firing.
        # Start with current range, then compare consecutive current images.
        self._torpedo_fresh_distance = None
        cancel_reason = "capability_not_confirmed"
        try:
            # Configuration or a digit 3 alone never authorizes a weapon switch.
            for index in range(2):
                before = self._torpedo_frame(size)
                if before is None:
                    rejected_frame = getattr(self, "_torpedo_observed_frame", None)
                    self._record_torpedo_preparation_skip(
                        analysis.image if rejected_frame is None else rejected_frame,
                        analysis, getattr(self, "_torpedo_frame_reject_reason", None)
                        or "battle_frame_unconfirmed")
                    return
                veto = self._torpedo_navigation_veto(before, analysis)
                if veto:
                    self._record_torpedo_preparation_skip(before, analysis, veto)
                    return
                capability = detect_torpedo_weapon(before, backend)
                if capability is not True:
                    self._record_torpedo_preparation_skip(before, analysis, cancel_reason, weapon=capability)
                    return
                observed = self._torpedo_target(before, target, analysis, minimum, maximum)
                if observed is None:
                    self._record_torpedo_preparation_skip(
                        before, analysis, getattr(self, "_torpedo_target_reject_reason", None)
                        or "target_lost_or_changed")
                    return
                target, distance = observed
                if index == 0:
                    time.sleep(.15)
            record(before, "before", target=target, distance_km=distance)
            cancel_reason = "intervention"
            if self._torpedo_paused():
                return
            if not self._torpedo_frame_fresh():
                self._record_torpedo_preparation_skip(before, analysis, "recognition_frame_stale")
                return
            rect = get_client_rect(self.hwnd)
            if (rect["width"], rect["height"]) != size:
                self._record_torpedo_preparation_skip(before, analysis, "client_size_changed")
                return
            self._torpedo_restore_pending = True
            cancel_reason = "selection_failed"
            if self.gamepad.torpedo() is False:
                return
            time.sleep(.25)
            # Several fresh OCR/geometry cycles take ~3 s each on the live
            # client. Bound the whole attempt separately from each frame's
            # input freshness, so a six-second budget cannot prevent all aim.
            deadline = time.monotonic() + min(30.0, max(2.0, float(
                self.strategy.get("torpedo_alignment_timeout_seconds", 30.0),
            )))
            previous_aligned = None
            selection_observations = 0
            selection_confirmed = False
            distance_retry_used = False
            locked = False
            previous_error = None
            worsening = 0
            moves = 0
            last_status = None
            def fire_visual(status, frame, why):
                nonlocal fired, last_frame, cancel_reason
                if self._torpedo_paused():
                    cancel_reason = "intervention"
                    return False
                rect = get_client_rect(self.hwnd)
                if (rect["width"], rect["height"]) != size:
                    cancel_reason = "client_resized"
                    return False
                record(frame, "before", aligned="visual", firing=True)
                cancel_reason = "fire_input_cancelled"
                if (not self._torpedo_input_allowed(size, deadline)
                        or self.gamepad.fire_torpedo() is False):
                    return False
                fired = True
                self._last_torpedo_release = time.monotonic()
                self.last_torpedo = self._last_torpedo_release
                self.events.publish(
                    "torpedo.launch_attempt", target_distance_km=distance,
                    lead_point=None, aim_point=None, alignment_error_px=None,
                )
                logger.info("鱼雷%s已派发：距离 %.1fkm", why, distance)
                time.sleep(.2)
                after = self._torpedo_frame(size)
                last_frame = after
                if after is not None:
                    cooldown = self._read_torpedo_receipt(after, status)
                    record(after, "after", fired=True,
                           confirmed=(cooldown or 0) > 0, cooldown=cooldown)
                    if (cooldown or 0) > 0:
                        self.events.publish("torpedo.launch_confirmed",
                                            cooldown_seconds=cooldown)
                    else:
                        self._torpedo_receipt = PendingLaunchReceipt(
                            status, size, self._torpedo_frame_captured_at,
                            time.monotonic() + 18.)
                        logger.info("鱼雷发射输入已派发，装填反馈未确认；等待下次 HUD 复核")
                return True
            for _ in range(12):
                # Saving the previous frame here cannot age the input proof
                # of the next capture, and bounds memory/disk backlog so HP
                # checks continue throughout a longer aiming attempt.
                if not flush_records():
                    cancel_reason = "intervention"
                    return
                cancel_reason = "alignment_timeout"
                if time.monotonic() > deadline:
                    break
                cancel_reason = "battle_frame_unconfirmed"
                frame = self._torpedo_frame(size)
                last_frame = frame
                if frame is None:
                    cancel_reason = getattr(self, "_torpedo_frame_reject_reason", None) or cancel_reason
                    return
                veto = self._torpedo_navigation_veto(frame, analysis)
                if veto:
                    cancel_reason = veto
                    return
                cancel_reason = "target_lost_or_changed"
                observed = self._torpedo_target(frame, target, analysis, minimum, maximum)
                if observed is None:
                    cancel_reason = getattr(self, "_torpedo_target_reject_reason", None) or cancel_reason
                    if cancel_reason == "target_distance_changed" and not distance_retry_used:
                        # One new HUD frame may recover a transient OCR jump.
                        # Keep the last accepted distance and invalidate earlier alignment.
                        distance_retry_used = True
                        previous_aligned = previous_error = None
                        worsening = 0
                        record(frame, "observation", rejected=cancel_reason, retry=True)
                        continue
                    return
                target, distance = observed
                status = inspect_torpedo_hud(frame, before, target, backend)
                last_status = status
                if time.monotonic() > deadline:
                    cancel_reason = "alignment_timeout"
                    break
                if not self._torpedo_frame_fresh():
                    cancel_reason = "recognition_frame_stale"
                    return
                record(
                    frame, "observation", target=target, distance_km=distance,
                    selected=status.selected, loaded=status.loaded_arc,
                    bearing_available=getattr(status, "bearing_available", True),
                    cooldown=status.cooldown_seconds, aim=status.aim_point,
                    lead=status.lead_point, error_px=status.alignment_error_px,
                    aligned=status.safe_to_fire,
                    frame_age_seconds=time.monotonic() - self._torpedo_frame_captured_at,
                )
                selection_observations += 1
                if (status.cooldown_seconds or 0) > 0:
                    cancel_reason = "weapon_reloading"
                    return
                if status.weapon_is_torpedo is False and not status.selected:
                    # Only positive evidence that the HUD still shows a
                    # non-torpedo weapon cancels; an unreadable icon after a
                    # successful 3-press must not block the attack.
                    previous_aligned = None
                    if selection_observations < 3:
                        time.sleep(.18)
                        continue
                    cancel_reason = "weapon_not_ready"
                    return
                selection_confirmed = True
                centered_tolerance = max(10, analysis.width * .008)
                # Target-centering alone supplies no torpedo lead. Only the
                # actual prediction line aligned with the available green
                # firing fan can establish either consecutive fire proof.
                if (status.aligned and status.bearing_available
                        and status.lead_point is not None
                        and status.aim_point is not None):
                    previous_error = None
                    worsening = 0
                    stable = (previous_aligned is not None and math.dist(
                        previous_aligned.lead_point, status.lead_point,
                    ) <= max(18, analysis.width * .02))
                    if stable:
                        if self._torpedo_paused():
                            cancel_reason = "intervention"
                            return
                        rect = get_client_rect(self.hwnd)
                        if (rect["width"], rect["height"]) != size:
                            cancel_reason = "client_resized"
                            return
                        record(frame, "before", aligned=True, firing=True)
                        cancel_reason = "fire_input_cancelled"
                        if (not self._torpedo_input_allowed(size, deadline)
                                or self.gamepad.fire_torpedo() is False):
                            return
                        fired = True
                        self._last_torpedo_release = time.monotonic()
                        self.last_torpedo = self._last_torpedo_release
                        self.events.publish(
                            "torpedo.launch_attempt", target_distance_km=distance,
                            lead_point=status.lead_point, aim_point=status.aim_point,
                            alignment_error_px=status.alignment_error_px,
                        )
                        logger.info("鱼雷对齐复核后发射已派发：距离 %.1fkm，%s", distance,
                                    "准星锁定目标" if status.alignment_error_px is None
                                    else f"偏差 {status.alignment_error_px:.1f}px")
                        time.sleep(.2)
                        after = self._torpedo_frame(size)
                        last_frame = after
                        if after is not None:
                            cooldown = self._read_torpedo_receipt(after, status)
                            confirmed = (cooldown or 0) > 0
                            record(
                                after, "after", fired=True, confirmed=confirmed,
                                cooldown=cooldown,
                            )
                            if confirmed:
                                self.events.publish("torpedo.launch_confirmed", cooldown_seconds=cooldown)
                            else:
                                self._torpedo_receipt = PendingLaunchReceipt(
                                    status, size, self._torpedo_frame_captured_at, time.monotonic() + 18.)
                                logger.info("鱼雷发射输入已派发，装填反馈未确认；等待下次 HUD 复核")
                        else:
                            self.events.publish("torpedo.launch_unconfirmed",
                                                reason=self._torpedo_frame_reject_reason or "receipt_frame_missing")
                            self._last_torpedo_attempt = time.monotonic()
                        return
                    previous_aligned = status
                    time.sleep(.18)
                    continue
                previous_aligned = None
                if moves >= 8:
                    cancel_reason = "alignment_step_limit"
                    break
                if status.lead_point is not None and status.aim_point is not None:
                    error = status.lead_point[0] - status.aim_point[0]
                    if previous_error is not None and abs(error) > abs(previous_error) + max(4, analysis.width * .004):
                        worsening += 1
                        if worsening >= 2:
                            cancel_reason = "alignment_not_converging"
                            break
                    else:
                        worsening = 0
                    previous_error = error
                else:
                    # A target-centering or lock frame has no comparable
                    # launch/lead error. Start a new convergence sequence
                    # when both independently measured axes return.
                    previous_error = None
                    worsening = 0
                    # X is used only for torpedo targeting, never as secondary
                    # designation. Refuse ambiguous enemies around the reticle.
                    reticle = getattr(status, "reticle_point", None)
                    if reticle is None or status.lead_point is not None:
                        cancel_reason = "prediction_or_aim_missing"
                        return
                    error = target[0] - reticle[0]
                    if abs(error) <= max(15, analysis.width * .04) and not locked:
                        central = [p for p in self.vision.find_enemies_in_viewport(frame)
                                   if abs(p[0] - reticle[0]) <= analysis.width * .07]
                        if (len(central) != 1
                                or not self._torpedo_input_allowed(size, deadline)):
                            cancel_reason = "target_lock_unconfirmed"
                            return
                        if self.gamepad.lock() is False:
                            return
                        locked = True
                        time.sleep(.2)
                        continue
                    if abs(error) <= centered_tolerance:
                        # X has already been sent for this unique target.
                        # At close range the white prediction line is often
                        # absent from the captured UI colours, which used to
                        # cancel every attack. Fire directly along the
                        # centred reticle inside a conservative close range;
                        # longer shots still require the prediction geometry.
                        visual_km = float(self.strategy.get("torpedo_visual_fire_km", 3.0))
                        if locked and visual_km > 0 and distance is not None and distance <= visual_km:
                            fire_visual(status, frame, "近距离直射")
                            return
                        time.sleep(.18)
                        continue
                # Bringing a side target into the firing view needs larger
                # bounded steps; once both axes exist, use fine alignment.
                limit = max(8, round(analysis.width * (.024 if status.ready_to_align else .04)))
                dx = round(max(-limit, min(limit, error * .35)))
                if dx == 0:
                    # The launcher may still be traversing. Observe instead of
                    # firing while its highlight has not caught up with aim.
                    time.sleep(.18)
                    continue
                if (not self._torpedo_input_allowed(size, deadline)
                        or self.gamepad.aim_relative(dx, 0) is False):
                    cancel_reason = "aim_input_cancelled"
                    return
                moves += 1
                time.sleep(.18)
            else:
                cancel_reason = ("bearing_unavailable"
                                 if getattr(status, "bearing_available", True) is False
                                 else "alignment_observation_limit")
            if (not fired and selection_confirmed and last_status is not None
                    and last_status.bearing_available
                    and distance is not None and minimum <= distance <= maximum
                    and distance <= float(self.strategy.get("torpedo_visual_fire_km", 3.0))
                    and cancel_reason in {"alignment_timeout", "alignment_step_limit",
                                          "alignment_observation_limit",
                                          "alignment_not_converging"}):
                # Last-resort shot: the user's fallback is to launch rather
                # than stand down when the white line cannot be measured.
                logger.info("鱼雷对齐未完成（%s），兜底发射", cancel_reason)
                fire_visual(last_status, last_frame if last_frame is not None else before, "兜底")
            if not fired:
                logger.info("鱼雷瞄准未在限时内连续对齐，本次取消发射")
        except Exception:
            cancel_reason = "recognition_or_input_failed"
            logger.exception("鱼雷瞄准检查失败；本次不再尝试发射")
            if not getattr(self, "_torpedo_restore_pending", False):
                self._record_torpedo_preparation_skip(
                    analysis.image if before is None else before, analysis,
                    getattr(self, "_torpedo_frame_reject_reason", None) or cancel_reason)
        finally:
            if last_frame is None and getattr(self, "_torpedo_restore_pending", False):
                last_frame = getattr(self, "_torpedo_observed_frame", None)
            if last_frame is not None:
                record(last_frame, "result", fired=fired,
                       cancel_reason=None if fired else cancel_reason)
            if not fired and getattr(self, "_torpedo_restore_pending", False):
                self.events.publish("torpedo.aim_cancelled", reason=cancel_reason,
                                    target_distance_km=distance)
                logger.info("鱼雷未发射：%s（距离 %s km）", cancel_reason,
                            f"{distance:.1f}" if distance is not None else "未知")
            if (getattr(self, "_torpedo_restore_pending", False)
                    and getattr(self, "_torpedo_receipt", None) is None
                    and cancel_reason not in {"shore_brake", "coast_fix_unavailable"}):
                self._restore_torpedo_guns()
            flush_records()
            flush_health = getattr(self, "_flush_health_transition_evidence", None)
            if callable(flush_health):
                flush_health()

    def _finish_tick(self, analysis: BattleAnalysis):
        command = self.last_movement_command
        native_rudder = self._sync_manual_helm()
        if analysis.health_recognized and analysis.health <= 0.0:
            analysis.autopilot_enabled = analysis.autopilot_confirmed = False
            analysis.rudder_indicator = "neutral"
        elif self.opening_autopilot_active:
            analysis.autopilot_enabled = True
            analysis.autopilot_confirmed = self._native_autopilot_confirmed
            analysis.rudder_indicator = "autopilot"
        elif native_rudder:
            analysis.rudder_indicator = "A" if native_rudder < 0 else "D"
        elif native_rudder is None and command is not None and abs(float(command.rudder)) >= 0.1:
            analysis.rudder_indicator = "left" if command.rudder < 0 else "right"
        else:
            analysis.rudder_indicator = "neutral"
        dispatch = getattr(self.gamepad, "last_dispatch", None)
        recovering = self.current_movement_mode.startswith("recovery:")
        coast_braking = self._shore_hold and not self._shore_reverse
        applied_throttle = (0. if coast_braking else getattr(dispatch, "throttle", None) if recovering else
                            (None if command is None else command.throttle))
        applied_rudder = (getattr(dispatch, "rudder", None) if recovering else
                          (None if command is None else command.rudder))
        if native_rudder is not None and not self.opening_autopilot_active:
            applied_rudder = native_rudder
        self.events.publish(
            "battle.tick",
            tick=self.tick,
            in_battle=analysis.in_battle,
            health=analysis.health,
            health_recognized=analysis.health_recognized,
            hud_layout=analysis.hud_layout,
            on_fire=analysis.on_fire,
            flooding=analysis.flooding,
            fire_anchor_dial=self._last_fire_anchors[0],
            fire_anchor_ship=self._last_fire_anchors[1],
            fire_anchor_status=self._last_fire_status_anchor,
            flood_anchor_status=self._last_flood_status_anchor,
            enemies=max(len(analysis.enemies), analysis.minimap_enemy_count),
            target_track_id=analysis.target_track_id,
            # Keep the public/control distance aligned with movement logic.
            # Viewport OCR remains available separately for diagnostics only.
            target_distance_km=analysis.minimap_distance_km,
            viewport_distance_km=analysis.target_distance_km,
            minimap_distance_km=analysis.minimap_distance_km,
            distance_source=(
                "minimap_grid"
                if analysis.minimap_distance_km is not None
                else "unknown"
            ),
            distance_confidence=analysis.distance_confidence,
            distance_ocr_raw=analysis.distance_ocr_raw,
            minimap_distance=analysis.minimap_distance,
            capture_point_distance_km=analysis.capture_point_distance_km,
            inside_capture_point=analysis.inside_capture_point,
            confirmed_cap=analysis.confirmed_cap,
            bow_near_shore=analysis.bow_near_shore,
            stern_water=analysis.stern_water,
            coast_checked=analysis.coast_checked,
            route_phase=analysis.route_phase,
            route_progress=analysis.route_progress,
            route_waypoint=analysis.route_waypoint,
            route_arrived=analysis.route_arrived,
            island_distance=analysis.island_distance,
            minimap_heading=analysis.minimap_heading,
            minimap_player=analysis.minimap_player_normalized,
            capture_zones=analysis.capture_zones,
            navigation_target=analysis.navigation_target_normalized,
            selected_enemy=analysis.nearest_enemy_normalized,
            steering_target=self._kinematic_target_normalized(analysis)[0],
            steering_target_kind=analysis.kinematic_target,
            secondary_angle_deg=analysis.secondary_course.angle_deg if analysis.secondary_course else None,
            enemy_bow_angle_deg=(abs(analysis.minimap_target_bearing)*180.
                                 if analysis.minimap_target_bearing is not None else None),
            minimap_target_bearing=analysis.minimap_target_bearing,
            speed_knots=analysis.speed_knots,
            speed_source=analysis.speed_source,
            drive_power_estimate=analysis.drive_power_estimate,
            drive_seed_source=analysis.drive_seed_source,
            steering_frame_age_ms=analysis.steering_frame_age_ms,
            yaw_rate_rad_s=self.yaw_motion.fresh_rate(time.monotonic()),
            minimap_islands=analysis.minimap_islands,
            map_geometry=analysis.minimap_geometry,
            island_layer_state="confirmed" if self._battle_map_islands else "candidate" if analysis.minimap_islands else "unknown",
            static_map_source=self._static_map_source,
            contact_scan=analysis.contact_scan, minimap_contacts=analysis.minimap_contacts,
            enemy_candidate_count=analysis.enemy_candidate_count, pose_age_seconds=analysis.pose_age_seconds,
            pose_source=analysis.pose_source, heading_source=analysis.heading_source,
            ground_course=analysis.ground_course, observed_at=analysis.frame_observed_at,
            player_pose_cached=analysis.player_pose_cached,
            autopilot_enabled=analysis.autopilot_enabled,
            autopilot_confirmed=analysis.autopilot_confirmed,
            rudder_indicator=analysis.rudder_indicator,
            movement_mode=self.current_movement_mode,
            throttle=applied_throttle,
            rudder=applied_rudder,
            movement_reason=self.last_movement_reason,
            movement_verified=self.movement_verified,
        )
        if self.tick % 4 == 0:
            logger.info(
                "[%03d] HP:%s 装填:%s 敌人:%s 距离:%s 鱼雷:%s 反馈:%s",
                self.tick,
                f"{analysis.health * 100:.0f}%"
                if analysis.health_recognized
                else "识别中",
                "完成" if analysis.reload_ready else "等待",
                max(len(analysis.enemies), analysis.minimap_enemy_count),
                "未知"
                if analysis.minimap_distance_km is None
                else f"{analysis.minimap_distance_km:.1f}km(小地图)",
                "有" if analysis.torpedoes_incoming else "无",
                "已确认" if self.movement_verified else "等待",
            )
        perf.maybe_summary()
        self.tick += 1
        flush_health_evidence = getattr(self, "_flush_health_transition_evidence", None)
        if callable(flush_health_evidence):
            flush_health_evidence()

    @property
    def current_movement_mode(self) -> str:
        mode = self._last_movement_mode
        if isinstance(mode, MovementMode):
            return mode.value
        return str(mode or "idle")

    @property
    def ocr_status(self) -> str:
        analysis = self.last_analysis
        if analysis is not None and analysis.target_distance_km is not None:
            return "stable"
        if self.distance_ocr_service is not None and self.distance_ocr_service.pending:
            return "reading"
        if analysis is not None and analysis.visible_target:
            return "searching"
        return "no_target"

    @property
    def ocr_provider(self) -> str:
        return str(
            getattr(self.distance_reader, "execution_provider", "custom")
            or "custom"
        )

    @property
    def manual_intervention_latched(self) -> bool:
        return bool(self.intervention.latched)

    @property
    def manual_intervention_active(self) -> bool:
        return bool(
            self._manual_intervention_active
            or self._intervention_command_paused()
        )

    @property
    def manual_intervention_seconds(self) -> float:
        return self.intervention.continuous_seconds()

    @property
    def manual_intervention_remaining_seconds(self) -> float:
        return float(getattr(self.intervention, "remaining_seconds", 0.0))

    @property
    def damage_control_ready(self) -> bool:
        retry_seconds = max(1.0, float(
            self.strategy.get("damage_control_retry_seconds", 3.0)
        ))
        now = time.monotonic()
        return (
            now - self.last_damage_control >= retry_seconds
            and now - self._last_damage_control_attempt >= retry_seconds
        )

    @property
    def heal_ready(self) -> bool:
        return self.other_consumables_ready

    @property
    def other_consumables_ready(self) -> bool:
        cooldown = float(
            self.strategy.get(
                "other_consumable_cooldown_seconds",
                self.strategy.get("heal_cooldown_seconds", 30.0),
            )
        )
        return time.monotonic() - self.last_heal >= cooldown

    def stop(self, *, release_input: bool = True):
        """Close runtime resources, optionally releasing game controls.

        ``release_input=False`` is reserved for a destroyed game HWND.  It
        avoids new telegraph input after the game closes. A leased steering
        key is always released without taking focus.
        """
        self._release_manual_steering()
        if release_input:
            self.gamepad.stop()
        self.events.publish("runtime.stopped", tick=self.tick)
        if self.distance_ocr_service is not None:
            self.distance_ocr_service.close()
        self._close_round_diagnostics()
