"""
Mars Orbital Reentry Simulation
================================
Models atmospheric entry for a rocket with:
  - Dry mass: 100 tonnes
  - Variable payload mass
  - Header tank: 30 tonnes propellant (always present)
  - Optional main tank: variable propellant
  - Engine ISP: 350s
 
Physics model:
  - Mars atmosphere: exponential density model (scale height ~11.1 km)
  - Aerodynamic drag + lift (ballistic trajectory assumed by default)
  - Gravity: Mars surface gravity 3.72 m/s²
  - Rocket equation for propulsive burns
  - RK4 numerical integration to handle the velocity-density feedback loop
"""
 
import math
import argparse
from dataclasses import dataclass, field
from typing import Optional
 
 
# ─── Mars Constants ────────────────────────────────────────────────────────────
 
MARS_GRAVITY        = 3.72          # m/s²
MARS_RADIUS         = 3_389_500     # m
MARS_SURFACE_P      = 636.0         # Pa  (mean surface pressure)
MARS_SCALE_HEIGHT   = 11_100.0      # m   (atmospheric scale height)
MARS_GAS_CONSTANT   = 192.11        # J/(kg·K)  (Mars-specific: R/M for CO₂ atmosphere)
MARS_SURFACE_TEMP   = 210.0         # K  (approximate mean)
MARS_LAPSE_RATE     = 2.5e-3        # K/m  (approximate adiabatic)
 
# Standard gravitational constant for Tsiolkovsky
G0 = 9.80665  # m/s²  (standard gravity for ISP definition)
 
 
# ─── Atmosphere Model ──────────────────────────────────────────────────────────
 
def mars_temperature(altitude: float) -> float:
    """Simple linear lapse rate model. Clamps at mesosphere."""
    T = MARS_SURFACE_TEMP - MARS_LAPSE_RATE * altitude
    return max(T, 120.0)  # don't go below ~120 K
 
 
def mars_pressure(altitude: float) -> float:
    """Barometric formula with variable temperature."""
    # Numerically integrate for accuracy, but exponential approximation is fine:
    # P = P0 * exp(-altitude / H)
    return MARS_SURFACE_P * math.exp(-altitude / MARS_SCALE_HEIGHT)
 
 
def mars_density(altitude: float) -> float:
    """Air density via Mars-specific ideal gas law: ρ = P / (R_mars * T)"""
    P = mars_pressure(altitude)
    T = mars_temperature(altitude)
    return P / (MARS_GAS_CONSTANT * T)
 
 
def mars_gravity(altitude: float) -> float:
    """Gravity decreases with altitude."""
    return MARS_GRAVITY * (MARS_RADIUS / (MARS_RADIUS + altitude)) ** 2
 
 
# ─── Aerodynamic Coefficient Tables ──────────────────────────────────────────
#
# CL and CD vs angle of attack, from CFD analysis of Starship reentry.
# AoA convention: 0° = nose-first, 90° = belly-flat broadside to flow.
#
# CL table — (aoa_deg, CL)
_CL_TABLE = [
    (-20.0, -3.2),
    (  0.0,  0.0),
    ( 20.0,  3.2),
    ( 40.0,  3.8),
    ( 60.0,  2.8),
    ( 80.0,  1.0),
    (100.0, -1.0),
    (140.0, -2.4),
]
 
# CD table — (aoa_deg, CD)
_CD_TABLE = [
    (-20.0,  1.1),
    (  0.0,  0.2),
    ( 20.0,  1.1),
    ( 40.0,  3.4),
    ( 60.0,  5.4),
    ( 80.0,  6.5),
    (100.0,  6.2),
    (120.0,  4.8),
    (140.0,  3.1),
]
 
# CL to AoA
 
def cl_to_aoa(target_cl):
    best_aoa = 0.0
    best_err = float("inf")
 
    for aoa, cl in _CL_TABLE:
        err = abs(cl - target_cl)
        if err < best_err:
            best_err = err
            best_aoa = aoa
 
    return best_aoa
 
# Lift to angle of attack
 
def lift_to_aoa(lift, state, vehicle):
    q = 0.5 * state.density * state.velocity**2
 
    if q < 1e-6:
        return 0.0  # avoid divide-by-zero in near-vacuum
 
    cl = lift / (q * vehicle.reference_area)
 
    return cl_to_aoa(cl)
 
 
def _interp_coeff(table: list[tuple[float, float]], aoa_deg: float) -> float:
    """
    Linear interpolation of an aero coefficient from a (aoa, coeff) table.
    Clamps to the table's min/max AoA range.
    """
    # Clamp to table range
    aoa_deg = max(table[0][0], min(table[-1][0], aoa_deg))
    # Find surrounding points
    for i in range(len(table) - 1):
        x0, y0 = table[i]
        x1, y1 = table[i + 1]
        if x0 <= aoa_deg <= x1:
            t = (aoa_deg - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return table[-1][1]
 
 
def aoa_from_fpa(fpa_deg: float, flipped: bool = False) -> float:
    """
    Convert flight path angle to angle of attack.
 
    Belly-flat (flipped=False):
      The vehicle flies broadside — AoA = 90° - FPA
      At FPA=0° (horizontal) → AoA=90° (pure broadside)
      At FPA=90° (vertical)  → AoA=0°  (nose-first)
 
    Engine-first (flipped=True):
      The vehicle is pointed retrograde — AoA = FPA
      At FPA=90° (vertical descent, engines down) → AoA=90°
    """
    if flipped:
        return max(0.0, min(150.0, fpa_deg))
    else:
        return max(0.0, min(150.0, 90.0 - fpa_deg))
 
 
def cl_from_fpa(fpa_deg: float, flipped: bool = False) -> float:
    """Return CL for the current FPA and orientation."""
    return _interp_coeff(_CL_TABLE, aoa_from_fpa(fpa_deg, flipped))
 
 
def cd_from_fpa(fpa_deg: float, flipped: bool = False) -> float:
    """Return CD for the current FPA and orientation."""
    return _interp_coeff(_CD_TABLE, aoa_from_fpa(fpa_deg, flipped))
 
 
def aoa_from_cl(cl_target: float, table: list[tuple[float, float]] = _CL_TABLE) -> float:
    """
    Inverse-interpolate the CL table: given a desired lift coefficient,
    return the AoA that produces it.
 
    Searches segments in table order and returns the first AoA whose
    segment brackets cl_target. This favors the ascending 0->40 deg
    branch (small positive CL, which is what level-flight / altitude-hold
    needs) since it's checked first. Clamps to the table extremes if
    cl_target is outside the table's achievable range entirely.
    """
    for i in range(len(table) - 1):
        x0, y0 = table[i]
        x1, y1 = table[i + 1]
        if y1 == y0:
            continue
        lo, hi = (y0, y1) if y1 > y0 else (y1, y0)
        if lo <= cl_target <= hi:
            t = (cl_target - y0) / (y1 - y0)
            return x0 + t * (x1 - x0)
    # Out of range entirely — clamp to whichever extreme is closer.
    if cl_target <= table[0][1]:
        return table[0][0]
    return table[-1][0]
 
 
@dataclass
class Vehicle:
    dry_mass: float          = 100_000.0   # kg  (100 tonnes)
    payload_mass: float      = 0.0         # kg
    header_propellant: float = 30_000.0    # kg  (always loaded)
    main_propellant: float   = 0.0         # kg  (optional)
    isp: float               = 350.0       # s
 
    # Aerodynamics — coefficients are now AoA-dependent (see CL/CD tables above)
    # reference_area is the only fixed parameter needed
    reference_area: float = 500.0  # m²  (~10 m diameter belly)
 
    @property
    def total_propellant(self) -> float:
        return self.header_propellant + self.main_propellant
 
    @property
    def initial_mass(self) -> float:
        return self.dry_mass + self.payload_mass + self.total_propellant
 
    @property
    def dry_plus_payload(self) -> float:
        return self.dry_mass + self.payload_mass
 
    def exhaust_velocity(self) -> float:
        """Effective exhaust velocity Ve = Isp * g0"""
        return self.isp * G0
 
    def delta_v_available(self) -> float:
        """Tsiolkovsky rocket equation: ΔV = Ve * ln(m0/mf)"""
        m0 = self.initial_mass
        mf = self.dry_plus_payload
        if mf <= 0 or m0 <= mf:
            return 0.0
        return self.exhaust_velocity() * math.log(m0 / mf)
 
 
# ─── Simulation State ─────────────────────────────────────────────────────────
 
@dataclass
class State:
    altitude: float    # m above surface
    velocity: float    # m/s  (positive = downward in entry frame)
    fpa: float         # flight path angle, degrees below horizon (0 = horizontal, 90 = straight down)
    mass: float        # kg (decreases during burns)
    time: float        # s
    prop_remaining: float  # kg
 
    # Derived / logged
    drag_force: float    = 0.0
    lift_force: float    = 0.0            # aerodynamic lift (N), perpendicular to velocity
    gravity_force: float = 0.0            # total gravitational force (N) — curves path
    gravity_along: float = 0.0            # gravity component along velocity (N) — speeds up craft
    thrust_force: float  = 0.0
    deceleration: float  = 0.0            # m/s²
    dynamic_pressure: float = 0.0         # Pa
    density: float       = 0.0
 
    # Flip state — False = belly flat (AoA=90-FPA), True = engine-first vertical (AoA=FPA)
    flipped: bool = False
 
    # Current angle of attack, deg. Normally just a readout of aoa_from_fpa(),
    # but during an altitude hold this is commanded directly (decoupled from
    # FPA) — see AltitudeHoldPhase / compute_altitude_hold_aoa().
    aoa: float = 0.0
 
 
@dataclass
class BurnEvent:
    """A propulsive burn during reentry."""
    thrust: float              # N
    target_landing_v: float    = 10.0      # m/s — desired touchdown speed
    
    landing_alt_min: float = 0.0
    landing_alt_max: float = 100.0
    
    flip_altitude: float       = 2_000.0  # m — begin flip at 2km, after most drag braking
    max_rotation_rate: float   = 30.0     # deg/s — max FPA rotation rate
 
    used: bool                 = False    # armed once ignition condition is met
 
 
@dataclass
class AltitudeHoldPhase:
    """
    Aerodynamic altitude hold.
 
    Once the vehicle descends to `hold_altitude`, AoA is commanded directly
    (decoupled from FPA — see compute_altitude_hold_aoa()) to level the
    vehicle off and hold that altitude until velocity drops below
    `exit_velocity`, at which point control reverts to the normal
    FPA-driven aoa_from_fpa() behavior (and eventually the flip maneuver).
 
    AoA can't snap instantly — `max_rotation_rate` caps how fast it's
    allowed to change per second, same idea as BurnEvent.max_rotation_rate.
    """
    hold_altitude: float     = 10_000.0   # m — altitude to hold
    exit_velocity: float     = 100.0     # m/s — hold ends once slower than this
    max_rotation_rate: float = 15.0       # deg/s — max AoA rotation rate during hold
    level_gain: float        = 0.6       # 1/s — how hard the controller pulls FPA toward 0°
    active: bool              = False     # True while the hold is currently engaged
    done: bool                = False     # True once the hold has been triggered and exited
 
 
def required_lift_for_level_flight(state: State, vehicle: Vehicle, gain: float) -> float:
    """
    Lift force (N) needed to drive FPA toward 0° (level flight) at the
    vehicle's current altitude/velocity/mass/FPA.
 
    Derived from the vehicle's own dfpa/dt equation
    (see compute_derivatives): setting the desired dfpa/dt to a proportional
    decay of the current FPA (-gain * fpa) and solving for the L that
    produces it. At fpa=0 this reduces to the pure equilibrium condition
    L = m*(g - v^2/r) discussed in the level-flight derivation; away from
    fpa=0 it adds a pull-up term so the vehicle actively levels off instead
    of just holding whatever glide angle it arrived at.
    """
    h, v, m = state.altitude, state.velocity, state.mass
    if v <= 1.0:
        return 0.0
    fpa_rad = math.radians(state.fpa)
    g = mars_gravity(h)
    r = MARS_RADIUS + h
    g_perp = g * math.cos(fpa_rad)
    centripetal = (v ** 2 / r) * math.cos(fpa_rad) ** 2
    L_required = m * (g_perp - centripetal + v * gain * fpa_rad)
    return max(L_required, 0.0)  # this controller only pulls up, never pushes down
 
 
def compute_altitude_hold_aoa(state: State, vehicle: Vehicle, hold: "AltitudeHoldPhase",
                               dt: float) -> float:
    """
    Compute the AoA to command this step during an altitude hold.
 
    1. Work out the lift needed to level off (required_lift_for_level_flight).
    2. Convert that to the CL needed given current dynamic pressure.
    3. Invert the CL table to find the AoA that produces that CL.
    4. Rate-limit the change from the previously commanded AoA by
       hold.max_rotation_rate * dt.
    """
    rho = mars_density(state.altitude)
    q = 0.5 * rho * state.velocity ** 2
    if q <= 1e-6:
        aoa_target = state.aoa
    else:
        L_required = required_lift_for_level_flight(state, vehicle, hold.level_gain)
        cl_required = L_required / (q * vehicle.reference_area)
        # Clamp to what the table can actually deliver before inverting.
        cl_min = min(y for _, y in _CL_TABLE)
        cl_max = max(y for _, y in _CL_TABLE)
        cl_required = max(cl_min, min(cl_max, cl_required))
        aoa_target = aoa_from_cl(cl_required)
 
    max_step = hold.max_rotation_rate * dt
    delta = max(-max_step, min(max_step, aoa_target - state.aoa))
    return state.aoa + delta
 
 
def compute_burn_start(state: State, vehicle: Vehicle,
                        thrust: float, target_v: float = 10.0,
                        target_alt_min: float = 0.0,
                        target_alt_max: float = 100.0) -> bool:
    """
    Return True if the engines should ignite right now.
 
    Goal: touch down at v <= target_v, with that speed reached somewhere
    inside [target_alt_min, target_alt_max]. If that's not achievable at
    all, fall back to whichever ignition timing minimizes impact velocity.
    """
    if state.prop_remaining < 100.0:
        return False
 
    Ve = vehicle.exhaust_velocity()
    dt = 0.1
 
    def simulate_burn(h, v, fpa, m, prop):
        """Simulate a continuous burn; stop at v<=target_v or at h<=0."""
        for _ in range(200_000):
            if h <= 0.0:
                return {"reached_target": False, "alt_at_target": None, "impact_v": v}
            if v <= target_v:
                return {"reached_target": True, "alt_at_target": h, "impact_v": v}
            fpa_rad = math.radians(fpa)
            rho = mars_density(h); g = mars_gravity(h)
            q   = 0.5 * rho * v**2
            D   = q * cd_from_fpa(fpa, state.flipped) * vehicle.reference_area
            g_along = g * math.sin(fpa_rad)
            g_perp  = g * math.cos(fpa_rad)
            r = MARS_RADIUS + h
            centripetal = (v**2 / r) * math.cos(fpa_rad)**2
            cur_thrust = thrust if prop > 0 else 0.0   # coast on if prop runs out
            thrust_accel = cur_thrust / m
            dv   = (g_along - D/m - thrust_accel) * dt
            dfpa = math.degrees((g_perp - centripetal) / v) * dt if v > 1.0 else 0.0
            dm   = -(cur_thrust / Ve) * dt
            v    = max(v + dv, 0.0)
            fpa  = max(0.0, min(90.0, fpa + dfpa))
            h   += -v * math.sin(math.radians(fpa)) * dt
            m    = max(m + dm, vehicle.dry_plus_payload)
            prop = max(prop + dm, 0.0)
        return {"reached_target": False, "alt_at_target": None, "impact_v": v}
 
    def coast_forward(h, v, fpa, m, dt_total):
        """Simulate coasting (no thrust) for dt_total seconds."""
        steps = max(int(dt_total / dt), 1)
        for _ in range(steps):
            if h <= 0.0 or v < 0.1:
                break
            fpa_rad = math.radians(fpa)
            rho = mars_density(h); g = mars_gravity(h)
            q   = 0.5 * rho * v**2
            D   = q * cd_from_fpa(fpa, state.flipped) * vehicle.reference_area
            g_along = g * math.sin(fpa_rad)
            g_perp  = g * math.cos(fpa_rad)
            r = MARS_RADIUS + h
            centripetal = (v**2 / r) * math.cos(fpa_rad)**2
            dv   = (g_along - D/m) * dt
            dfpa = math.degrees((g_perp - centripetal) / v) * dt if v > 1.0 else 0.0
            v    = max(v + dv, 0.0)
            fpa  = max(0.0, min(90.0, fpa + dfpa))
            h   += -v * math.sin(math.radians(fpa)) * dt
        return h, v, fpa
 
    def in_window(outcome):
        return (outcome["reached_target"]
                and target_alt_min <= outcome["alt_at_target"] <= target_alt_max)
 
    def badness(outcome):
        """Lower is better. 0 = landed in the window."""
        if outcome["reached_target"] and in_window(outcome):
            return 0.0
        if outcome["reached_target"]:
            return outcome["alt_at_target"] - target_alt_max
        return 1e12 + outcome["impact_v"]
 
    now = simulate_burn(state.altitude, state.velocity, state.fpa,
                         state.mass, state.prop_remaining)
 
    # Scale the lookahead to the timestep actually in use at this altitude.
    # A fixed 1.0s lookahead is fine (even necessary, to avoid high-altitude
    # noise) while descent is slow, but this vehicle's thrust-to-weight
    # ratio is high enough that near the ground the "safe to wait" window
    # can be narrower than 1 full second — a fixed 1.0s probe overreacts
    # there and triggers ignition a beat too early.
    lookahead_s = adaptive_dt(state.altitude)
    h2, v2, fpa2 = coast_forward(state.altitude, state.velocity,
                                  state.fpa, state.mass, lookahead_s)
    later = simulate_burn(h2, v2, fpa2, state.mass, state.prop_remaining)
 
    # +1.0 tolerance: at very high altitude, "now" vs "1s from now" differ
    # by fractions of a degree of FPA, which — over a 15,000+ second
    # unpowered coast — amplifies into meaningless sub-1-m/s noise in the
    # predicted impact velocity. Without this margin that noise flips the
    # decision randomly and reignites at 300 km again.
    if badness(later) <= badness(now) + 1.0:
        return False  # waiting is at least as good — delay ignition
    return True       # igniting now is meaningfully better — do it
 
    # ── Part 1: coast without engines ────────────────────────────────────────
    h, v, fpa, = coast_forward(state.altitude, state.velocity,
                                  state.fpa, state.mass, 20_000.0)
    if h <= 0.0 and v <= target_v:
        return False  # drag alone handles it — never need to ignite
 
    # ── Part 2: would burning right now succeed at all? ─────────────────────
    if not burn_would_succeed(state.altitude, state.velocity, state.fpa,
                               state.mass, state.prop_remaining):
        return True  # already marginal — ignite immediately, last resort
 
    # ── Part 3: would waiting a bit longer and burning THEN also succeed? ───
    lookahead_s = 1.0
    h2, v2, fpa2 = coast_forward(state.altitude, state.velocity,
                                  state.fpa, state.mass, lookahead_s)
    later_ok = burn_would_succeed(h2, v2, fpa2, state.mass, state.prop_remaining)
 
    return not later_ok   # only ignite now if waiting would no longer work
 
 
# ─── Simulation Runner ────────────────────────────────────────────────────────
 
# Mars gravitational parameter
MARS_GM = MARS_GRAVITY * MARS_RADIUS**2   # m^3/s^2
 
 
def deorbit_burn_conditions(orbit_altitude: float = 300_000.0,
                             periapsis_altitude: float = -50_000.0) -> tuple[float, float]:
    """
    Compute post-deorbit-burn velocity and FPA at the given circular orbit altitude.
    The burn is a retrograde impulse at apoapsis to lower periapsis to periapsis_altitude.
    Returns (velocity_ms, fpa_deg_below_horizon).
    """
    r_apo  = MARS_RADIUS + orbit_altitude
    r_peri = MARS_RADIUS + periapsis_altitude
    a      = (r_apo + r_peri) / 2.0
    # At apoapsis the velocity is purely tangential
    v_post_burn = math.sqrt(MARS_GM * (2.0 / r_apo - 1.0 / a))
    # FPA is 0° immediately after the burn (still at apoapsis, moving horizontally)
    return v_post_burn, 0.0
 
 
def adaptive_dt(altitude: float) -> float:
    """
    Return integration timestep based on altitude:
      > 50 km → dt = 10 s
      15-50 km → dt = 5 s
      5-15 km → dt = 1 s
      < 5 km  → dt = 0.2 s
    """
    if altitude > 50_000.0:
        return 10.0
    elif altitude > 15_000.0:
        return 5.0
    elif altitude > 11_000.0:
        return 5.0
    elif altitude > 5_000.0:
        return 1.0
    else:
        return 0.2
 
def run_simulation(
    vehicle: Vehicle,
    orbit_altitude: float     = 300_000.0,   # m — circular orbit height
    periapsis_altitude: float = -50_000.0,   # m — target periapsis after deorbit burn
    burn_events: Optional[list[BurnEvent]]   = None,
    altitude_hold: Optional[AltitudeHoldPhase] = None,
    verbose: bool             = True,
) -> list[State]:
    """
    Run the full reentry simulation starting from a circular orbit.
 
    Adaptive timestep:
      Phase 1: dt= 10 s  above 50 km   (logged every 10 s)
      Phase 2: dt= 10 s  20–50 km      (logged every 10 s)
      Phase 3: dt= 1 s  10–20 km    (logged every 1 s)
      Phase 4: dt= 0.1s bellow 10 km    (logged every 0.1 s)
 
    Landing burn ignition is computed automatically each step below 15 km:
    the engines light the moment a forward projection shows touchdown ≤ target_v.
    """
    if burn_events is None:
        burn_events = []
 
    # Compute post-deorbit-burn initial conditions
    v0, fpa0 = deorbit_burn_conditions(orbit_altitude, periapsis_altitude)
    v_circ   = math.sqrt(MARS_GM / (MARS_RADIUS + orbit_altitude))
    delta_v_deorbit = v_circ - v0
 
    state = State(
        altitude       = orbit_altitude,
        velocity       = v0,
        fpa            = fpa0,
        mass           = vehicle.initial_mass,
        time           = 0.0,
        prop_remaining = vehicle.total_propellant,
    )
 
    history: list[State] = [state]
 
    if verbose:
        w = 98
        print(f"\n{'─'*w}")
        print(f"  MARS REENTRY SIMULATION")
        print(f"{'─'*w}")
        print(f"  Vehicle:         dry={vehicle.dry_mass/1000:.0f}t  "
              f"payload={vehicle.payload_mass/1000:.1f}t  "
              f"prop={vehicle.total_propellant/1000:.1f}t  "
              f"total={vehicle.initial_mass/1000:.1f}t")
        print(f"  ΔV available:    {vehicle.delta_v_available():.1f} m/s  (Isp={vehicle.isp}s)")
        print(f"  Circular orbit:  {orbit_altitude/1000:.0f} km  →  v_circ = {v_circ:.2f} m/s")
        print(f"  Deorbit burn:    −{delta_v_deorbit:.2f} m/s  →  v = {v0:.2f} m/s, "
              f"periapsis = {periapsis_altitude/1000:.0f} km")
        print(f"  FPA at burn:     {fpa0:.1f}° (steepens naturally under gravity)")
        print(f"{'─'*w}")
        print(f"  {'Time(s)':>9}  {'Alt(km)':>8}  {'Vel(m/s)':>9}  {'FPA(°)':>8}  "
              f"{'Decel(g)':>9}  {'DynQ(Pa)':>10}  {'Density':>12}  {'Prop(t)':>8}  {'dt':>5}")
        print(f"{'─'*w}")
 
    max_decel = 0.0
    max_dyn_q = 0.0
    next_log  = 0.0
 
    while state.altitude > 0.0 and state.velocity > 0.1:
 
        dt = adaptive_dt(state.altitude)
        if state.altitude > 50_000.0:
            log_int = 10.0
        elif state.altitude > 15_000.0:
            log_int = 5
        elif state.altitude > 11_000.0:
            log_int = 5
        elif state.altitude > 5_000.0:
            log_int = 1
        else:
            log_int = 0.2
 
        # ── Altitude hold: engage / hold / exit ─────────────────────────────────
        aoa_override = None
 
        # 1. ALTITUDE HOLD LOGIC (only triggers / state changes)
        if altitude_hold is not None and not altitude_hold.done:
            if (not altitude_hold.active and
                state.altitude <= altitude_hold.hold_altitude):
 
                altitude_hold.active = True
 
                if verbose:
                    print(
                        f"\n*** ALTITUDE HOLD ENGAGED *** "
                        f"alt={state.altitude/1000:.3f} km "
                        f"vel={state.velocity:.1f} m/s "
                        f"fpa={state.fpa:.1f}° "
                        f"t={state.time:.1f} s\n"
                    )
 
        if altitude_hold is not None and altitude_hold.active:
            aoa_override = compute_altitude_hold_aoa(state, vehicle, altitude_hold, dt)
 
        else:
            aoa_override = None
 
 
        if verbose and aoa_override is not None:
            cl = _interp_coeff(_CL_TABLE, aoa_override)
 
 
        # ── ALTITUDE HOLD EXIT LOGIC ─────────────────────────────────────────────
        if altitude_hold.active:
            if state.altitude < 2_000.0 or state.velocity < altitude_hold.exit_velocity:
                altitude_hold.active = False
                altitude_hold.done = True
 
# ── ALTITUDE HOLD CONTROL ────────────────────────────────────────────────
 
            aoa_override = None
 
            if altitude_hold.active:
 
                v_vertical = state.velocity * math.sin(math.radians(state.fpa))
 
                target_vertical_velocity = 0.0
                error = v_vertical - target_vertical_velocity
 
                k = 0.5  # tune later
 
                required_vertical_accel = MARS_GRAVITY + k * error
 
                required_lift = state.mass * required_vertical_accel
 
                aoa_override = lift_to_aoa(required_lift, state, vehicle)
 
        # ── Determine thrust ──────────────────────────────────────────────────
        thrust = 0.0
        for i, burn in enumerate(burn_events):
            # Auto-ignition: check forward projection each step below 15 km
            if (
                not burn.used
                and state.prop_remaining > 0
                and (
                    altitude_hold.done
                )
                and compute_burn_start(
                    state,
                    vehicle,
                    burn.thrust,
                    burn.target_landing_v,
                    burn.landing_alt_min,
                    burn.landing_alt_max,
                )
            ):
                burn.used = True
                if verbose:
                    print(
                        f"\n  *** LANDING BURN IGNITION ***  "
                        f"alt={state.altitude/1000:.3f} km  "
                        f"vel={state.velocity:.1f} m/s  "
                        f"t={state.time:.1f} s  "
                        f"prop={state.prop_remaining/1000:.1f}t\n"
                    )
 
            if (
                burn.used
                and state.prop_remaining > 0
            ):
                thrust = burn.thrust
                break
 
        new_state = rk4_step(state, vehicle, dt, thrust, aoa_override)
        new_state.flipped = state.flipped  # carry forward
 
        # ── Flip maneuver ─────────────────────────────────────────────────────
        # Once below flip_altitude, rotate FPA toward 90° at max_rotation_rate.
        # Once vertical (FPA=90°), mark as flipped — AoA mapping switches.
        for burn in burn_events:
            if new_state.altitude <= burn.flip_altitude:
                target_fpa = 90.0
                max_step   = burn.max_rotation_rate * dt
                fpa_error  = target_fpa - new_state.fpa
                if abs(fpa_error) <= max_step:
                    new_state.fpa = target_fpa
                    if not new_state.flipped:
                        new_state.flipped = True
                        if verbose:
                            print(f"\n  *** FLIP COMPLETE — engines-down vertical ***  "
                                  f"alt={new_state.altitude/1000:.3f} km  "
                                  f"t={new_state.time:.1f} s\n")
                else:
                    new_state.fpa += math.copysign(max_step, fpa_error)
                break
 
        max_decel = max(max_decel, new_state.deceleration / G0)
        max_dyn_q = max(max_dyn_q, new_state.dynamic_pressure)
 
        if verbose and state.time >= next_log:
            print(f"  {state.time:>9.1f}  "
                  f"{state.altitude/1000:>8.3f}  "
                  f"{state.velocity:>9.2f}  "
                  f"{state.fpa:>8.4f}  "
                  f"{state.deceleration/G0:>9.5f}  "
                  f"{state.dynamic_pressure:>10.3f}  "
                  f"{state.density:>12.7f}  "
                  f"{state.prop_remaining/1000:>8.3f}  "
                  f"{dt:>5.1f}")
            next_log += log_int
 
        history.append(new_state)
        state = new_state
 
        if state.velocity < 1.0 and state.altitude < 500:
            break
 
    if verbose:
        w = 98
        print(f"{'─'*w}")
        print(f"\n  ── FINAL STATE ────────────────────────────────────────")
        print(f"  Time:            {state.time:.1f} s  ({state.time/10:.2f} min)")
        print(f"  Altitude:        {state.altitude:.1f} m")
        print(f"  Velocity:        {state.velocity:.2f} m/s")
        print(f"  FPA:             {state.fpa:.4f}°")
        print(f"  Prop remaining:  {state.prop_remaining/1000:.3f} t")
        print(f"  Peak decel:      {max_decel:.4f} g")
        print(f"  Peak dyn-Q:      {max_dyn_q:.3f} Pa")
        landed = state.altitude < 100
        print(f"  Outcome:         {'✓ LANDED' if landed else '✗ DID NOT REACH SURFACE'}")
        if landed:
            s = state.velocity
            rating = 'SURVIVABLE' if s < 5 else 'HARD LANDING' if s < 20 else 'CRASH'
            print(f"  Impact speed:    {s:.2f} m/s  ({rating})")
        print(f"{'─'*w}\n")
 
    return history
 
def compute_derivatives(state: State, vehicle: Vehicle,
                         thrust: float = 0.0,
                         aoa_override: Optional[float] = None) -> tuple[float, float, float, float]:
    """
    Returns (d_altitude/dt, d_velocity/dt, d_fpa/dt, d_mass/dt)
 
    Uses a 2-DOF point-mass model:
      - Along velocity vector: gravity_along - drag - thrust
      - Perpendicular to velocity: gravity_perp - centripetal + lift
 
    CL and CD are normally looked up from AoA tables via FPA (the vehicle
    holds a fixed belly-flat/engine-first orientation relative to its
    flight path). If aoa_override is given, AoA is instead commanded
    directly — decoupled from FPA — which is how altitude-hold works: it
    lets the vehicle pick a small AoA (small CL) even while FPA is being
    driven toward 0° by that same lift.
    Lift acts perpendicular to velocity — does not directly change speed
    but resists FPA steepening, keeping the vehicle in dense air longer.
 
    Sign convention:
      altitude: positive upward
      velocity: magnitude (always positive), direction given by fpa
      fpa: degrees below local horizon (0=horizontal, 90=vertical dive)
    """
    h = state.altitude
    v = state.velocity
    fpa_rad = math.radians(state.fpa)
    m = state.mass
 
    rho = mars_density(h)
    g   = mars_gravity(h)
 
    # Dynamic pressure
    q = 0.5 * rho * v**2
 
    # AoA-dependent coefficients — either commanded directly (altitude
    # hold) or derived from FPA + flip state (normal ballistic/flip mode)
    if aoa_override is not None:
        CD = _interp_coeff(_CD_TABLE, aoa_override)
        CL = _interp_coeff(_CL_TABLE, aoa_override)
    else:
        CD = cd_from_fpa(state.fpa, state.flipped)
        CL = cl_from_fpa(state.fpa, state.flipped)
 
    # Drag (opposes motion — along velocity vector)
    D = q * CD * vehicle.reference_area
 
    # Lift (perpendicular to velocity — curves trajectory away from surface)
    L = q * CL * vehicle.reference_area
 
    # Decompose gravity along and perpendicular to velocity
    g_along  = g * math.sin(fpa_rad)   # accelerates downward-moving vehicle
    g_perp   = g * math.cos(fpa_rad)   # curves trajectory toward surface
 
    # Centripetal relief (horizontal velocity component only)
    r = MARS_RADIUS + h
    centripetal = (v**2 / r) * math.cos(fpa_rad)**2
 
    # Thrust (along velocity vector, retrograde)
    thrust_accel = thrust / m if m > 0 else 0.0
 
    # Speed: drag and thrust slow you, gravity_along speeds you up
    dv_dt = g_along - (D / m) - thrust_accel
 
    # FPA: gravity steepens, centripetal and lift resist steepening
    dfpa_dt = math.degrees((g_perp - centripetal - L / m) / v) if v > 1.0 else 0.0
 
    # Altitude
    dh_dt = -v * math.sin(fpa_rad)
 
    # Mass flow
    if thrust > 0 and state.prop_remaining > 0:
        dm_dt = -thrust / vehicle.exhaust_velocity()
    else:
        dm_dt = 0.0
 
    return dh_dt, dv_dt, dfpa_dt, dm_dt
 
 
def rk4_step(state: State, vehicle: Vehicle, dt: float,
             thrust: float = 0.0, aoa_override: Optional[float] = None) -> State:
    """
    4th-order Runge-Kutta integration step.
 
    aoa_override, when given, is held constant across all four RK4
    substeps (same simplification already used for thrust) and is what
    lets altitude-hold command AoA independently of FPA.
    """
 
    def derivs(h, v, fpa, m, prop):
        s = State(altitude=h, velocity=v, fpa=fpa, mass=m,
                  time=state.time, prop_remaining=prop,
                  flipped=state.flipped)
        return compute_derivatives(s, vehicle, thrust, aoa_override)
 
    h0, v0, fpa0, m0, prop0 = (state.altitude, state.velocity,
                                 state.fpa, state.mass, state.prop_remaining)
 
    k1h, k1v, k1fpa, k1m = derivs(h0, v0, fpa0, m0, prop0)
 
    h1  = h0  + 0.5*dt*k1h
    v1  = max(v0  + 0.5*dt*k1v, 0.0)
    fpa1= fpa0+ 0.5*dt*k1fpa
    m1  = max(m0  + 0.5*dt*k1m, vehicle.dry_plus_payload)
    p1  = max(prop0 + 0.5*dt*k1m, 0.0)
    k2h, k2v, k2fpa, k2m = derivs(h1, v1, fpa1, m1, p1)
 
    h2  = h0  + 0.5*dt*k2h
    v2  = max(v0  + 0.5*dt*k2v, 0.0)
    fpa2= fpa0+ 0.5*dt*k2fpa
    m2  = max(m0  + 0.5*dt*k2m, vehicle.dry_plus_payload)
    p2  = max(prop0 + 0.5*dt*k2m, 0.0)
    k3h, k3v, k3fpa, k3m = derivs(h2, v2, fpa2, m2, p2)
 
    h3  = h0  + dt*k3h
    v3  = max(v0  + dt*k3v, 0.0)
    fpa3= fpa0+ dt*k3fpa
    m3  = max(m0  + dt*k3m, vehicle.dry_plus_payload)
    p3  = max(prop0 + dt*k3m, 0.0)
    k4h, k4v, k4fpa, k4m = derivs(h3, v3, fpa3, m3, p3)
 
    new_h   = h0   + (dt/6)*(k1h   + 2*k2h   + 2*k3h   + k4h)
    new_v   = max(v0   + (dt/6)*(k1v   + 2*k2v   + 2*k3v   + k4v), 0.0)
    new_fpa = fpa0 + (dt/6)*(k1fpa + 2*k2fpa + 2*k3fpa + k4fpa)
    new_m   = max(m0   + (dt/6)*(k1m   + 2*k2m   + 2*k3m   + k4m),
                  vehicle.dry_plus_payload)
 
    prop_burned = m0 - new_m
    new_prop = max(prop0 - prop_burned, 0.0)
 
    # Clamp FPA to [0, 90] — don't let it fly back up or overshoot vertical
    new_fpa = max(0.0, min(90.0, new_fpa))
 
    new_state = State(
        altitude=new_h,
        velocity=new_v,
        fpa=new_fpa,
        mass=new_m,
        time=state.time + dt,
        prop_remaining=new_prop,
    )
 
    # Fill in diagnostics
    rho   = mars_density(new_h)
    g_new = mars_gravity(new_h)
    q_new = 0.5 * rho * new_v**2
    if aoa_override is not None:
        CD_new = _interp_coeff(_CD_TABLE, aoa_override)
        CL_new = _interp_coeff(_CL_TABLE, aoa_override)
        new_state.aoa = aoa_override
    else:
        CD_new = cd_from_fpa(new_fpa, state.flipped)
        CL_new = cl_from_fpa(new_fpa, state.flipped)
        new_state.aoa = aoa_from_fpa(new_fpa, state.flipped)
    new_state.density          = rho
    new_state.dynamic_pressure = q_new
    new_state.drag_force       = q_new * CD_new * vehicle.reference_area
    new_state.lift_force       = q_new * CL_new * vehicle.reference_area
    new_state.gravity_force    = g_new * new_m
    new_state.gravity_along    = g_new * math.sin(math.radians(new_fpa)) * new_m
    new_state.thrust_force     = thrust
    new_state.deceleration     = (new_state.drag_force + thrust) / new_m
 
    return new_state
 
 
# ─── CSV Export ───────────────────────────────────────────────────────────────
 
def export_csv(history: list[State], filename: str = "reentry_data.csv") -> None:
    """Save full trajectory to CSV for plotting."""
    import csv
    fields = ["time_s", "altitude_m", "velocity_ms", "fpa_deg", "aoa_deg",
              "mass_kg", "prop_remaining_kg", "deceleration_ms2",
              "decel_g", "drag_force_N", "lift_force_N", "gravity_total_N",
              "gravity_along_N", "thrust_N", "dynamic_pressure_Pa", "density_kgm3"]
    with open(filename, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in history:
            w.writerow({
                "time_s":             round(s.time, 2),
                "altitude_m":         round(s.altitude, 1),
                "velocity_ms":        round(s.velocity, 2),
                "fpa_deg":            round(s.fpa, 3),
                "aoa_deg":            round(s.aoa, 2),
                "mass_kg":            round(s.mass, 1),
                "prop_remaining_kg":  round(s.prop_remaining, 1),
                "deceleration_ms2":   round(s.deceleration, 4),
                "decel_g":            round(s.deceleration / G0, 4),
                "drag_force_N":       round(s.drag_force, 1),
                "lift_force_N":       round(s.lift_force, 1),
                "gravity_total_N":    round(s.gravity_force, 1),
                "gravity_along_N":    round(s.gravity_along, 1),
                "thrust_N":           round(s.thrust_force, 1),
                "dynamic_pressure_Pa":round(s.dynamic_pressure, 2),
                "density_kgm3":       round(s.density, 8),
            })
    print(f"  → Saved trajectory to {filename}")
 
 
# ─── CLI Entry Point ──────────────────────────────────────────────────────────
 
def main():
    parser = argparse.ArgumentParser(
        description="Mars Reentry Simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
 
    # Vehicle
    parser.add_argument("--payload",    type=float, default=0.0,
                        help="Payload mass (tonnes)")
    parser.add_argument("--main-prop",  type=float, default=0.0,
                        help="Main tank propellant (tonnes)")
    parser.add_argument("--isp",        type=float, default=350.0,
                        help="Engine ISP (seconds)")
    parser.add_argument("--cd",         type=float, default=1.5,
                        help="Drag coefficient")
    parser.add_argument("--area",       type=float, default=78.5,
                        help="Reference area m² (heatshield)")
 
    # Entry conditions
    parser.add_argument("--alt",        type=float, default=125.0,
                        help="Entry altitude (km)")
    parser.add_argument("--vel",        type=float, default=5500.0,
                        help="Entry velocity (m/s)")
    parser.add_argument("--fpa",        type=float, default=15.0,
                        help="Entry flight path angle (° below horizon)")
 
    # Sim
    parser.add_argument("--dt",         type=float, default=0.1,
                        help="Integration time step (s)")
    parser.add_argument("--log",        type=float, default=10.0,
                        help="Log interval (s)")
    parser.add_argument("--csv",        type=str,   default=None,
                        help="Export trajectory CSV to this filename")
 
    # Landing burn (auto-ignition timing)
    parser.add_argument("--burn-thrust",   type=float, default=3*2_745_862,
                        help="Landing burn thrust (N), default = 3 engines")
    parser.add_argument("--target-land-v", type=float, default=5.0,
                        help="Target landing velocity (m/s)")
 
    # Altitude hold (aerodynamic, AoA decoupled from FPA)
    parser.add_argument("--hold-alt",      type=float, default=5.0,
                        help="Altitude to hold (km)")
    parser.add_argument("--hold-exit-v",   type=float, default=100.0,
                        help="Hold ends once velocity drops below this (m/s)")
    parser.add_argument("--hold-rot-rate", type=float, default=5.0,
                        help="Max AoA rotation rate during hold (deg/s)")
    parser.add_argument("--no-hold",       action="store_true",
                        help="Disable altitude hold entirely")
 
    args = parser.parse_args()
 
    vehicle = Vehicle(
        payload_mass    = args.payload * 1000,
        main_propellant = args.main_prop * 1000,
    )
 
    burn_events = [
        BurnEvent(
            thrust           = args.burn_thrust,
            target_landing_v = args.target_land_v,
        )
    ]
 
    altitude_hold = None if args.no_hold else AltitudeHoldPhase(
        hold_altitude     = args.hold_alt * 1000,
        exit_velocity     = args.hold_exit_v,
        max_rotation_rate = args.hold_rot_rate,
    )
 
    history = run_simulation(
        vehicle            = vehicle,
        orbit_altitude     = args.alt * 1000,
        periapsis_altitude = -50_000,
        burn_events        = burn_events,
        altitude_hold      = altitude_hold,
    )
 
    if args.csv:
        export_csv(history, args.csv)
 
 
# ─── Quick demo when run directly ────────────────────────────────────────────
 
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        # Default demo — edit these values to change the scenario
        DEMO_PAYLOAD_T       = 100.0    # tonnes
        DEMO_MAIN_PROP_T     = 0.0   # tonnes
 
        # Altitude hold — edit these to change the hold behavior
        DEMO_HOLD_ALTITUDE_M      = 70_000.0   # m — altitude to hold
        DEMO_HOLD_EXIT_VELOCITY   = 500.0     # m/s — hold ends once slower than this
        DEMO_HOLD_MAX_ROT_RATE    = 30.0       # deg/s — max AoA rotation rate during hold
 
        print("Running demo scenario (no args supplied)...")
        print("  Use --help to see all options.\n")
 
        vehicle = Vehicle(
            payload_mass    = DEMO_PAYLOAD_T    * 1000,
            main_propellant = DEMO_MAIN_PROP_T  * 1000,
        )
 
        burns = [
            BurnEvent(
                thrust=3 * 2_745_862,            # 3 engines × 2,745,862 N
                target_landing_v=10.0,           # m/s target at touchdown
                flip_altitude=2_000.0,           # m — flip after drag braking
                max_rotation_rate=20.0,          # deg/s
                landing_alt_min=0.0,             # minimum altitude
                landing_alt_max=100.0,           # maximum altitude
            )
        ]
 
        altitude_hold = AltitudeHoldPhase(
            hold_altitude     = DEMO_HOLD_ALTITUDE_M,
            exit_velocity     = DEMO_HOLD_EXIT_VELOCITY,
            max_rotation_rate = DEMO_HOLD_MAX_ROT_RATE,
        )
 
        history = run_simulation(
            vehicle           = vehicle,
            orbit_altitude    = 300_000,
            periapsis_altitude= -50_000,
            burn_events       = burns,
            altitude_hold     = altitude_hold,
        )
 
        export_csv(history, "Starshipreentry.csv")
