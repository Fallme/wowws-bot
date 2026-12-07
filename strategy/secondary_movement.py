"""Station-first navigation for secondary-battery ships.

The ship slows to second notch on close contact and treats the central cap
as its persistent navigation objective. Enemy bearings only bias that route
while the nearest enemy is outside secondary range; they never cause an early
about-turn.  Navigation distance is derived from the white player marker and
red enemy markers on the minimap's 5 km grid.  Viewport OCR is deliberately
excluded because aircraft and friendly labels can be mistaken for the target.
"""

from dataclasses import dataclass, replace
from enum import Enum
import math
from strategy.secondary_course import SecondaryLeg


def fallback_contact_allowed(bearing, center_bearing, center_distance_km, *, crossed_center=False):
    """Allow contacts ahead that also make inward progress outside mid-map."""
    if bearing is None or not math.isfinite(bearing) or abs(bearing) > 0.46:
        return False
    if crossed_center or (center_distance_km is not None and center_distance_km <= 5.0):
        return True
    if center_bearing is None or not math.isfinite(center_bearing):
        return False
    return math.cos(math.pi * (bearing - center_bearing)) >= 0.25


class MovementMode(str, Enum):
    ROUTE_PLANNING = "route_planning"
    ROUTE_TRANSIT = "route_transit"
    OPENING = "opening"
    SEARCH = "search"
    APPROACH = "approach"
    BRAWL = "hold_range"
    CAPTURE = "hold_capture"
    SEPARATE = "separate"
    AVOID_ISLAND = "avoid_island"
    DISENGAGE = "disengage"
    EVADE = "evade"


@dataclass(frozen=True)
class SecondaryMovementInput:
    elapsed: float
    health: float
    visible_target: bool
    target_offset_x: float | None = None
    target_distance_km: float | None = None
    minimap_distance: float | None = None
    minimap_distance_km: float | None = None
    minimap_target_bearing: float | None = None
    map_center_bearing: float | None = None
    map_center_distance_km: float | None = None
    capture_point_bearing: float | None = None
    capture_point_distance_km: float | None = None
    inside_capture_point: bool = False
    confirmed_cap: bool = False
    secondary_course: SecondaryLeg | None = None
    route_phase: str = "unplanned"
    route_arrived: bool = False
    enemy_count: int = 0
    torpedoes_incoming: bool = False
    island_distance: float | None = None
    island_avoidance_rudder: float | None = None
    kinematic_rudder: float | None = None
    kinematic_avoidance_required: bool = False
    kinematic_all_paths_blocked: bool = False
    kinematic_collision_time_seconds: float | None = None
    kinematic_clearance_km: float | None = None
    kinematic_target: str = ""
    generic_fallback: bool = False
    crossed_center: bool = False
    yaw_rate: float | None = None
    bow_near_shore: bool = False


@dataclass(frozen=True)
class MovementCommand:
    mode: MovementMode
    throttle: float
    rudder: float
    reason: str


class SecondaryMovementController:
    """Drive into the central objective and keep secondary contact en route."""

    def __init__(
        self,
        *,
        preferred_side: int = 1,
        opening_seconds: float = 55.0,
        disengage_health: float = 0.28,
        secondary_enter_distance: float = 0.18,
        ideal_outer_distance: float = 0.15,
        ideal_inner_distance: float = 0.10,
        too_close_distance: float = 0.07,
        island_warning_distance: float = 0.04,
        island_emergency_distance: float = 0.02,
        secondary_range_km: float = 11.4,
        brake_start_km: float = 13.0,
        ideal_outer_km: float = 11.4,
        ideal_inner_km: float = 7.0,
        too_close_km: float = 4.5,
        brawl_map_distance: float | None = None,
        capture_throttle: float = 0.72,
        enemy_steering_weight: float = 0.84,
        center_steering_gain: float = 1.35,
        straight_opening_seconds: float = 12.0,
        secondary_target_km: float = 10.0,
        secondary_inner_km: float = 7.0,
        qe_speed_knots: float = 30.0,
        qe_rudder_shift_seconds: float = 15.0,
        qe_turning_radius_km: float = 1.0,
        pursue_enemies: bool = False,
    ):
        # Legacy distance-band arguments remain accepted so existing ship
        # configs load cleanly. Station-first control deliberately does not
        # turn away merely because an enemy is close or health is low.
        self.preferred_side = 1 if preferred_side >= 0 else -1
        self.pursue_enemies = pursue_enemies
        self.opening_seconds = max(0.0, float(opening_seconds))
        self.secondary_range_km = self._bounded(secondary_range_km, 2.0, 30.0)
        self.island_warning_distance = self._bounded(
            island_warning_distance, 0.025, 0.18
        )
        self.island_emergency_distance = self._bounded(
            island_emergency_distance, 0.012, self.island_warning_distance
        )
        self.capture_throttle = self._bounded(capture_throttle, 0.50, 0.85)
        self.enemy_steering_weight = self._bounded(
            enemy_steering_weight, 0.55, 0.90
        )
        self.center_steering_gain = self._bounded(
            center_steering_gain, 0.6, 2.0
        )
        self.straight_opening_seconds = self._bounded(
            straight_opening_seconds, 2.0, 12.0
        )
        self.secondary_target_km = self._bounded(
            min(secondary_target_km, self.secondary_range_km - 0.4), 4.0, 20.0
        )
        self.secondary_inner_km = self._bounded(
            min(secondary_inner_km, self.secondary_target_km - 0.5), 3.0, 15.0
        )
        self.qe_speed_knots = self._bounded(qe_speed_knots, 5.0, 60.0)
        self.qe_rudder_shift_seconds = self._bounded(
            qe_rudder_shift_seconds, 3.0, 45.0
        )
        self.qe_turning_radius_km = self._bounded(
            qe_turning_radius_km, 0.25, 3.0
        )
        # When the objective lies behind the current course, atan2 can jump
        # between +pi and -pi on adjacent minimap frames.  Keep one turn side
        # until the target is clearly ahead so steering cannot alternate into a
        # broad rear-half circle.
        self._objective_recovery_direction = 0
        self._contact_slowdown = False

    @staticmethod
    def _bounded(value: float, minimum: float, maximum: float) -> float:
        return max(minimum, min(float(value), maximum))

    @staticmethod
    def _clamp(value: float, limit: float = 1.0) -> float:
        return max(-limit, min(float(value), limit))

    def reset(self):
        self._objective_recovery_direction = 0
        self._contact_slowdown = False

    def _island_rudder(self, state: SecondaryMovementInput) -> float:
        if (
            state.kinematic_avoidance_required
            and state.kinematic_rudder is not None
        ):
            return self._clamp(state.kinematic_rudder)
        rudder = state.island_avoidance_rudder
        if rudder is None or abs(rudder) < 0.2:
            return 0.76 * self.preferred_side
        return 0.76 if rudder > 0 else -0.76

    def _evasion_rudder(self, state: SecondaryMovementInput) -> float:
        rudder = self._island_rudder(state)
        if abs(rudder) < 0.2:
            rudder = 0.76 * self.preferred_side
        return rudder

    @staticmethod
    def _enemy_bearing(state: SecondaryMovementInput) -> float | None:
        # Steering has exactly one source of truth: player/enemy markers on
        # the minimap. Viewport labels can belong to aircraft or allies.
        return state.minimap_target_bearing

    @classmethod
    def _forward_enemy_bearing(
        cls, state: SecondaryMovementInput
    ) -> float | None:
        """Return only a red contact that can be pursued without a U-turn."""
        bearing = cls._enemy_bearing(state)
        if bearing is None or abs(bearing) > 0.50:
            return None
        return bearing

    @staticmethod
    def _objective_bearing(state: SecondaryMovementInput) -> float | None:
        if state.capture_point_bearing is not None:
            return state.capture_point_bearing
        return state.map_center_bearing

    def _effective_distance(
        self, state: SecondaryMovementInput
    ) -> tuple[float | None, str]:
        if state.minimap_distance_km is not None:
            return state.minimap_distance_km, "小地图5km网格"
        # ``target_distance_km`` is retained in the input model for diagnostic
        # compatibility, but it is viewport OCR and must not steer the ship.
        return None, "未知"

    def _route_rudder(
        self,
        state: SecondaryMovementInput,
        *,
        pursue_enemy: bool,
        inside_capture: bool,
    ) -> float:
        objective = self._objective_bearing(state)
        if state.generic_fallback:
            # The forecast owns both alignment and coasting with A/D. Without
            # one, keep the centre as a wide goal instead of orbiting a point.
            if state.kinematic_rudder is not None:
                return self._clamp(state.kinematic_rudder)
            if inside_capture or (not state.crossed_center and state.map_center_distance_km is not None
                                  and state.map_center_distance_km <= 5.0):
                self._objective_recovery_direction = 0
                return 0.0
        objective_is_behind = bool(
            objective is not None and abs(objective) >= 0.52
        )
        if objective_is_behind and not inside_capture:
            if not self._objective_recovery_direction:
                if (
                    state.kinematic_rudder is not None
                    and abs(state.kinematic_rudder) >= 0.2
                ):
                    self._objective_recovery_direction = (
                        1 if state.kinematic_rudder > 0 else -1
                    )
                else:
                    self._objective_recovery_direction = (
                        1 if objective > 0 else -1
                    )
            # A half-rudder correction cannot recover a battleship already
            # steaming away from the objective.  Enemy markers are ignored
            # until this fixed-side U-turn brings the target ahead again.
            return 0.86 * self._objective_recovery_direction
        if (
            self._objective_recovery_direction
            and not inside_capture
            and objective is not None
            and abs(objective) > 0.18
        ):
            return 0.76 * self._objective_recovery_direction
        if objective is None or abs(objective) <= 0.18 or inside_capture:
            self._objective_recovery_direction = 0

        if state.kinematic_rudder is not None:
            return self._clamp(state.kinematic_rudder)

        # Outside the objective, a red contact may bias the helm only when the
        # fixed map objective is already in the forward cone.  This prevents a
        # contact in the spawn half from pulling the ship farther backward.
        enemy_allowed = bool(
            pursue_enemy
            and (
                inside_capture
                or objective is None
                or abs(objective) <= 0.28
            )
        )
        enemy = self._forward_enemy_bearing(state) if enemy_allowed else None
        if state.generic_fallback and not fallback_contact_allowed(
            enemy, state.map_center_bearing, state.map_center_distance_km,
            crossed_center=state.crossed_center,
        ):
            enemy = None
        if objective is None:
            bearing = enemy or 0.0
        elif enemy is None:
            bearing = objective
        else:
            # Once native autopilot has finished, a forward red contact owns
            # most of the course.  The central objective remains a weak anchor
            # against map-edge drift, but no rear contact may cause an about-turn.
            # A forward red contact should own the course once it is safe to
            # pursue.  The objective remains only as a guardrail against map
            # edge drift; the old 68% blend left secondary ships circling in
            # the rear half of the map instead of closing for damage.
            enemy_weight = min(
                0.90,
                self.enemy_steering_weight + (0.06 if inside_capture else 0.0),
            )
            bearing = objective * (1.0 - enemy_weight) + enemy * enemy_weight
        if state.generic_fallback and state.yaw_rate is not None:
            bearing -= state.yaw_rate * 5.0 / math.pi
        if abs(bearing) < 0.05:
            return 0.0
        # Normal navigation uses a broad, gradual arc. Hard rudder is reserved
        # for island/torpedo overrides so the ship does not look as if it has
        # decided to turn around immediately after spawning.
        limit = 0.38 if inside_capture else 0.46
        return self._clamp(bearing * self.center_steering_gain, limit)

    @staticmethod
    def _objective_text(state: SecondaryMovementInput) -> str:
        if state.generic_fallback and state.crossed_center:
            return "中央另一侧的可通航水域"
        if state.generic_fallback and state.map_center_distance_km is not None:
            return f"地图中心约{state.map_center_distance_km:.1f}km"
        if state.capture_point_distance_km is not None:
            return f"中央占领点约{state.capture_point_distance_km:.1f}km"
        if state.map_center_distance_km is not None:
            return f"地图中心约{state.map_center_distance_km:.1f}km"
        return "当前航向"

    def _route_reason_prefix(self, state: SecondaryMovementInput) -> str:
        if state.generic_fallback:
            return "穿过中央继续向前推进" if state.crossed_center else "按小地图航向驶向中央"
        objective = self._objective_bearing(state)
        if (
            not state.inside_capture_point
            and objective is not None
            and (
                abs(objective) >= 0.52
                or self._objective_recovery_direction
            )
        ):
            return "检测到舰首背离中央点，锁定单侧硬舵回正"
        return {
            "departure": "离开出生点",
            "transit": "沿预设航线驶向中央点",
            "final_approach": "进入中央占领点",
        }.get(state.route_phase, "驶向中央占领点")

    def _kinematic_avoidance_command(
        self, state: SecondaryMovementInput
    ) -> MovementCommand:
        collision_seconds = state.kinematic_collision_time_seconds
        emergency = bool(
            state.kinematic_all_paths_blocked or collision_seconds is None or collision_seconds <= 30.0
        )
        clearance_text = (
            f"，预测净空约{state.kinematic_clearance_km:.1f}km"
            if state.kinematic_clearance_km is not None
            else ""
        )
        collision_text = (
            f"约{collision_seconds:.0f}秒后进入岸线安全余量"
            if collision_seconds is not None
            else "候选航迹均不安全"
        )
        return MovementCommand(
            MovementMode.AVOID_ISLAND,
            throttle=(
                0.25 if state.kinematic_all_paths_blocked
                else 0.55 if emergency
                else (0.82 if state.inside_capture_point else 1.0)
            ),
            rudder=self._island_rudder(state),
            reason=(
                f"运动学预测{collision_text}，按{self.qe_speed_knots:.0f}节/"
                f"{self.qe_rudder_shift_seconds:.0f}秒舵效/"
                f"{self.qe_turning_radius_km:.1f}km转弯半径"
                + ("未找到满足净空的航迹，低速转向脱险" if state.kinematic_all_paths_blocked else "选择避障航迹")
                + clearance_text
                + (
                    f"；避山优先，安全后继续朝{state.kinematic_target}推进"
                    if state.kinematic_target
                    else ""
                )
            ),
        )

    def plan(self, state: SecondaryMovementInput) -> MovementCommand:
        distance = state.minimap_distance_km
        # Range alone is enough to slow down: the bearing may be unreadable
        # when the minimap grid is unknown, but a ship inside secondary range
        # must still drop to half speed.
        reliable_contact = (
            distance is not None and math.isfinite(distance) and distance > 0
        )
        if state.generic_fallback and state.minimap_target_bearing is not None:
            reliable_contact = reliable_contact and fallback_contact_allowed(
                state.minimap_target_bearing, state.map_center_bearing, state.map_center_distance_km,
                crossed_center=state.crossed_center,
            )
        # Use the ship's own reach; allow one kilometre before leaving contact.
        self._contact_slowdown = bool(reliable_contact and distance <= (
            self.secondary_range_km + (1.0 if self._contact_slowdown else 0.0)
        ))
        command = self._plan(state)
        in_cap = state.confirmed_cap and state.inside_capture_point
        if (self._contact_slowdown or in_cap) and command.mode not in {
            MovementMode.AVOID_ISLAND, MovementMode.EVADE, MovementMode.SEPARATE,
            MovementMode.DISENGAGE,
        }:
            command = replace(command, throttle=0.5,
                              reason=command.reason + ("；已进圈，保持半速" if in_cap
                                                       else f"；接敌{distance:.1f}km，保持半速"))
        if (state.bow_near_shore and command.mode == MovementMode.ROUTE_TRANSIT
                and abs(command.rudder) >= .75 and command.throttle > .5):
            command = replace(command, throttle=.5, reason="舰艏近岸且需大舵角，半速通过航段")
        return command

    def _plan(self, state: SecondaryMovementInput) -> MovementCommand:
        kinematic_emergency = bool(
            state.kinematic_avoidance_required
            and (
                state.kinematic_collision_time_seconds is None
                or state.kinematic_collision_time_seconds <= 30.0
            )
        )
        if kinematic_emergency:
            return self._kinematic_avoidance_command(state)

        if (
            state.kinematic_rudder is None
            and state.island_distance is not None
            and state.island_distance <= self.island_emergency_distance
        ):
            return MovementCommand(
                MovementMode.AVOID_ISLAND,
                throttle=0.32,
                rudder=self._island_rudder(state),
                reason="连续确认前方近岛，低速向净空侧绕行；不凭视觉单帧倒车",
            )

        if state.torpedoes_incoming:
            return MovementCommand(
                MovementMode.EVADE,
                throttle=1.0,
                rudder=self._evasion_rudder(state),
                reason="发现来袭鱼雷，保持全速向可通航一侧规避",
            )

        if state.kinematic_avoidance_required:
            return self._kinematic_avoidance_command(state)

        if (
            state.kinematic_rudder is None
            and state.island_distance is not None
            and state.island_distance <= self.island_warning_distance
        ):
            return MovementCommand(
                MovementMode.AVOID_ISLAND,
                throttle=0.82 if state.inside_capture_point else 1.0,
                rudder=self._island_rudder(state),
                reason="预测当前航路会撞岛，保持推进并向净空水域绕行",
            )

        distance, distance_source = self._effective_distance(state)
        if state.secondary_course:
            leg = state.secondary_course
            bearing = leg.bearing - (state.yaw_rate or 0.)*4./math.pi
            rudder = (state.kinematic_rudder if state.kinematic_rudder is not None else
                      self._clamp(bearing*1.8, .65) if abs(bearing) > .025 else 0.)
            return MovementCommand(MovementMode.APPROACH if leg.phase == "斜向接近" else MovementMode.BRAWL,
                                   leg.throttle, rudder, f"{leg.phase}；目标舷角 {leg.angle_deg:.0f}°")
        if state.confirmed_cap:
            inside = state.inside_capture_point
            rudder = (state.kinematic_rudder if state.kinematic_rudder is not None else
                      self._route_rudder(state, pursue_enemy=False, inside_capture=inside))
            return MovementCommand(MovementMode.CAPTURE if inside else MovementMode.ROUTE_TRANSIT,
                                   .5 if inside else 1., rudder,
                                   "占领圈内保持半速前进" if inside else "沿可通航航段驶向占领点")
        if state.elapsed < self.straight_opening_seconds and not state.generic_fallback:
            return MovementCommand(MovementMode.ROUTE_PLANNING, 1.0, 0.0,
                                   "开局直航建立真实航迹，避山始终优先")
        if (self.pursue_enemies and state.minimap_target_bearing is not None
                and (not state.generic_fallback or fallback_contact_allowed(
                    state.minimap_target_bearing, state.map_center_bearing,
                    state.map_center_distance_km, crossed_center=state.crossed_center))):
            bearing = state.minimap_target_bearing
            if state.generic_fallback and state.yaw_rate is not None:
                bearing -= state.yaw_rate * 5.0 / math.pi
            if abs(bearing) > 0.75:
                if not self._objective_recovery_direction:
                    self._objective_recovery_direction = 1 if bearing > 0 else -1
                bearing = abs(bearing) * self._objective_recovery_direction
            elif abs(bearing) < 0.4:
                self._objective_recovery_direction = 0
            in_range = distance is not None and distance <= self.secondary_target_km
            rudder = (state.kinematic_rudder if state.kinematic_rudder is not None
                      else (0.0 if (in_range and abs(bearing) <= 1/3) or abs(bearing) < 0.035 else self._clamp(bearing * 2)))
            return MovementCommand(
                MovementMode.BRAWL if in_range else MovementMode.APPROACH,
                0.5 if in_range else 1.0, rudder,
                "已进入副炮接战距离，保持接敌" if in_range else "敌舰优先，全速沿可通航路径进入副炮范围",
            )
        # Route-planner arrival is historical and can remain true after the
        # ship drifts out of a point.  Current minimap position is authoritative:
        # after the contacted enemy dies, resume full-speed travel until the
        # white player marker is actually back inside the objective.
        arrived = state.inside_capture_point

        # Until the central objective is reached, the route owns steering.
        # Enemies are observed for later contact but cannot pull the ship away
        # from its opening plan. Safety overrides above remain immediate.
        if not arrived:
            rudder = self._route_rudder(
                state,
                pursue_enemy=True,
                inside_capture=False,
            )
            objective = self._objective_text(state)
            phase_text = self._route_reason_prefix(state)
            target_suffix = (
                f"；运动学航迹朝{state.kinematic_target}收敛"
                if state.kinematic_rudder is not None
                and state.kinematic_target
                else ""
            )
            return MovementCommand(
                MovementMode.ROUTE_TRANSIT,
                throttle=1.0,
                rudder=rudder,
                reason=(
                    f"{phase_text}，四档全速推进；当前目标{objective}"
                    f"{target_suffix}"
                ),
            )

        enemy_outside = bool(
            distance is not None and distance > self.secondary_target_km + 0.8
        )
        rudder = self._route_rudder(
            state,
            pursue_enemy=True,
            inside_capture=state.inside_capture_point,
        )

        if distance is not None and distance < self.secondary_inner_km:
            return MovementCommand(
                MovementMode.BRAWL,
                throttle=0.62,
                rudder=rudder,
                reason=(
                    f"已到达点位，{distance_source}{distance:.1f}km过近；"
                    "保持向前低速通过，不倒船、不追逐身后目标"
                ),
            )

        if enemy_outside:
            return MovementCommand(
                MovementMode.APPROACH,
                throttle=1.0,
                rudder=rudder,
                reason=(
                    f"已到达点位，{distance_source}{distance:.1f}km超出理想副炮距离；"
                    f"向敌舰接近至约{self.secondary_target_km:.0f}km"
                ),
            )

        if distance is not None:
            return MovementCommand(
                MovementMode.BRAWL,
                throttle=0.82 if state.inside_capture_point else 0.88,
                rudder=rudder,
                reason=(
                    f"已到达点位，{distance_source}{distance:.1f}km在副炮有效区；"
                    f"维持约{self.secondary_target_km:.0f}km并兼顾留点"
                ),
            )

        if self._forward_enemy_bearing(state) is not None:
            return MovementCommand(
                MovementMode.APPROACH,
                throttle=1.0,
                rudder=rudder,
                reason="发现前方红点，敌距未确认，优先向敌舰方向推进接敌",
            )

        return MovementCommand(
            MovementMode.CAPTURE,
            throttle=self.capture_throttle,
            rudder=rudder,
            reason="已到达中央点，敌距未确认，保持推进搜索前方红点",
        )
