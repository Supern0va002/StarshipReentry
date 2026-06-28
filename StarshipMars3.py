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


# ─── Vehicle Configuration ────────────────────────────────────────────────────

@dataclass
class Vehicle:
    dry_mass: float          = 100_000.0   # kg  (100 tonnes)
    payload_mass: float      = 0.0         # kg
    header_propellant: float = 30_000.0    # kg  (always loaded)
    main_propellant: float   = 0.0         # kg  (optional)
    isp: float               = 350.0       # s

    # Aerodynamics
    drag_coefficient: float  = 0.84         # Cd (blunt body entry)
    reference_area: float    = 500        # m²  (~12.6 m diameter heatshield)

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
    drag_force: float  = 0.0
    gravity_force: float = 0.0
    thrust_force: float = 0.0
    deceleration: float = 0.0  # m/s²
    dynamic_pressure: float = 0.0  # Pa
    density: float = 0.0


@dataclass
class BurnEvent:
    """A propulsive burn during reentry."""
    thrust: float              # N
    target_landing_v: float    = 5.0    # m/s — desired touchdown speed
    used: bool                 = False  # armed once ignition condition is met


def compute_burn_start(state: State, vehicle: Vehicle,
                        thrust: float, target_v: float = 5.0) -> bool:
    """
    Return True if the engines should ignite right now.

    Strategy: run a fast forward simulation from the current state with engines
    firing and check if the vehicle reaches altitude=0 at or below target_v.
    If yes, ignite. If the projected landing speed is still above target, wait.

    Uses coarse dt=0.5s for speed — this projection runs every real timestep
    below 15 km so it needs to be quick.
    """
    # Only consider ignition below 15 km
    if state.altitude > 15_000.0:
        return False
    # If nearly out of prop, don't bother
    if state.prop_remaining < 100.0:
        return False

    # Project forward with burn active
    h   = state.altitude
    v   = state.velocity
    fpa = state.fpa
    m   = state.mass
    prop = state.prop_remaining
    Ve  = vehicle.exhaust_velocity()
    dt  = 0.1   # match main sim fine-phase dt for accuracy

    for _ in range(20_000):   # max ~2.8 hours of projection — more than enough
        if h <= 0.0:
            return v <= target_v
        if prop <= 0.0:
            # Ran out of prop mid-projection — won't make it; don't ignite yet
            # (actually means we should have ignited earlier — ignite now)
            return True
        if v < 0.1:
            return True

        fpa_rad = math.radians(fpa)
        rho = mars_density(h)
        g   = mars_gravity(h)
        q   = 0.5 * rho * v**2
        D   = q * vehicle.drag_coefficient * vehicle.reference_area
        g_along  = g * math.sin(fpa_rad)
        g_perp   = g * math.cos(fpa_rad)
        r = MARS_RADIUS + h
        centripetal = (v**2 / r) * math.cos(fpa_rad)
        thrust_accel = thrust / m

        dv  = (g_along - D/m - thrust_accel) * dt
        dfpa = math.degrees((g_perp - centripetal) / v) * dt if v > 1.0 else 0.0
        dh  = -v * math.sin(fpa_rad) * dt
        dm  = -(thrust / Ve) * dt

        v    = max(v + dv, 0.0)
        fpa  = max(0.0, min(90.0, fpa + dfpa))
        h    = h + dh
        m    = max(m + dm, vehicle.dry_plus_payload)
        prop = max(prop + dm, 0.0)

    return False  # projection timed out — shouldn't happen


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
      > 50 km  → dt = 60 s
      20–50 km → dt =  10 s
      10–20 km  → dt =  1 s
      < 10 km → dt = 0.1 s
    """
    if altitude > 50_000.0:
        return 60.0
    elif altitude > 20_000.0:
        return 10.0
    elif altitude > 10_000.0:
        return 1.0
    else:
        return 0.1


def run_simulation(
    vehicle: Vehicle,
    orbit_altitude: float     = 300_000.0,   # m — circular orbit height
    periapsis_altitude: float = -50_000.0,   # m — target periapsis after deorbit burn
    burn_events: Optional[list[BurnEvent]]   = None,
    verbose: bool             = True,
) -> list[State]:
    """
    Run the full reentry simulation starting from a circular orbit.

    Adaptive timestep:
      Phase 1: dt=60 s  above 50 km   (logged every 60 s)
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
    burn_end_times: dict[int, float] = {}

    while state.altitude > 0.0 and state.velocity > 0.1:

        dt = adaptive_dt(state.altitude)
        log_int = 60.0 if state.altitude > 20_000.0 else 10.0

        # ── Determine thrust ──────────────────────────────────────────────────
        thrust = 0.0
        for i, burn in enumerate(burn_events):
            # Auto-ignition: check forward projection each step below 15 km
            if (not burn.used
                    and state.prop_remaining > 0
                    and compute_burn_start(state, vehicle,
                                          burn.thrust, burn.target_landing_v)):
                burn.used = True
                burn_end_times[i] = state.time + (state.prop_remaining /
                                    (burn.thrust / vehicle.exhaust_velocity()))
                if verbose:
                    print(f"\n  *** LANDING BURN IGNITION ***  "
                          f"alt={state.altitude/1000:.3f} km  "
                          f"vel={state.velocity:.1f} m/s  "
                          f"t={state.time:.1f} s  "
                          f"prop={state.prop_remaining/1000:.1f}t\n")

            if (burn.used
                    and state.prop_remaining > 0
                    and state.time < burn_end_times.get(i, 0.0)):
                thrust = burn.thrust
                break

        new_state = rk4_step(state, vehicle, dt, thrust)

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
        print(f"  Time:            {state.time:.1f} s  ({state.time/60:.2f} min)")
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
                         thrust: float = 0.0) -> tuple[float, float, float, float]:
    """
    Returns (d_altitude/dt, d_velocity/dt, d_fpa/dt, d_mass/dt)

    Uses a 2-DOF point-mass model:
      - Along velocity vector (speed change)
      - Perpendicular to velocity (flight path angle change)

    Sign convention:
      altitude: positive upward
      velocity: magnitude (always positive), direction given by fpa
      fpa: degrees below local horizon (0=horizontal entry, 90=vertical dive)
    """
    h = state.altitude
    v = state.velocity
    fpa_rad = math.radians(state.fpa)
    m = state.mass

    rho = mars_density(h)
    g   = mars_gravity(h)

    # Dynamic pressure
    q = 0.5 * rho * v**2

    # Drag (always opposes motion)
    D = q * vehicle.drag_coefficient * vehicle.reference_area

    # Decompose gravity along and perpendicular to velocity
    g_along  =  g * math.sin(fpa_rad)   # accelerates downward-moving vehicle
    g_perp   =  g * math.cos(fpa_rad)   # curves trajectory toward surface

    # Centripetal / Earth curvature term (small but included)
    r = MARS_RADIUS + h
    centripetal = (v**2 / r) * math.cos(fpa_rad)

    # Thrust (along velocity vector, opposing drag = retrograde)
    thrust_accel = thrust / m if m > 0 else 0.0

    # Speed derivative: gravity_along pulls you faster, drag & thrust slow you
    dv_dt = g_along - (D / m) - thrust_accel

    # FPA derivative (rate of rotation of velocity vector)
    # Positive = steepening (diving more steeply)
    dfpa_dt = math.degrees((g_perp - centripetal) / v) if v > 1.0 else 0.0

    # Altitude derivative
    dh_dt = -v * math.sin(fpa_rad)   # negative = descending

    # Mass flow rate
    if thrust > 0 and state.prop_remaining > 0:
        dm_dt = -thrust / (vehicle.exhaust_velocity())
    else:
        dm_dt = 0.0

    return dh_dt, dv_dt, dfpa_dt, dm_dt


def rk4_step(state: State, vehicle: Vehicle, dt: float,
             thrust: float = 0.0) -> State:
    """4th-order Runge-Kutta integration step."""

    def derivs(h, v, fpa, m, prop):
        s = State(altitude=h, velocity=v, fpa=fpa, mass=m,
                  time=state.time, prop_remaining=prop)
        return compute_derivatives(s, vehicle, thrust)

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
    rho = mars_density(new_h)
    new_state.density        = rho
    new_state.dynamic_pressure = 0.5 * rho * new_v**2
    new_state.drag_force     = (new_state.dynamic_pressure *
                                vehicle.drag_coefficient * vehicle.reference_area)
    new_state.gravity_force  = mars_gravity(new_h) * new_m
    new_state.thrust_force   = thrust
    new_state.deceleration   = (new_state.drag_force + thrust) / new_m

    return new_state


# ─── CSV Export ───────────────────────────────────────────────────────────────

def export_csv(history: list[State], filename: str = "reentry_data.csv") -> None:
    """Save full trajectory to CSV for plotting."""
    import csv
    fields = ["time_s", "altitude_m", "velocity_ms", "fpa_deg",
              "mass_kg", "prop_remaining_kg", "deceleration_ms2",
              "decel_g", "drag_force_N", "gravity_N", "thrust_N",
              "dynamic_pressure_Pa", "density_kgm3"]
    with open(filename, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in history:
            w.writerow({
                "time_s":             round(s.time, 2),
                "altitude_m":         round(s.altitude, 1),
                "velocity_ms":        round(s.velocity, 2),
                "fpa_deg":            round(s.fpa, 3),
                "mass_kg":            round(s.mass, 1),
                "prop_remaining_kg":  round(s.prop_remaining, 1),
                "deceleration_ms2":   round(s.deceleration, 4),
                "decel_g":            round(s.deceleration / G0, 4),
                "drag_force_N":       round(s.drag_force, 1),
                "gravity_N":          round(s.gravity_force, 1),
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
    parser.add_argument("--log",        type=float, default=30.0,
                        help="Log interval (s)")
    parser.add_argument("--csv",        type=str,   default=None,
                        help="Export trajectory CSV to this filename")

    # Landing burn (auto-ignition timing)
    parser.add_argument("--burn-thrust",   type=float, default=3*2_745_862,
                        help="Landing burn thrust (N), default = 3 engines")
    parser.add_argument("--target-land-v", type=float, default=5.0,
                        help="Target landing velocity (m/s)")

    args = parser.parse_args()

    vehicle = Vehicle(
        payload_mass     = args.payload * 1000,
        main_propellant  = args.main_prop * 1000,
        isp              = args.isp,
        drag_coefficient = args.cd,
        reference_area   = args.area,
    )

    burn_events = [
        BurnEvent(
            thrust           = args.burn_thrust,
            target_landing_v = args.target_land_v,
        )
    ]

    history = run_simulation(
        vehicle            = vehicle,
        orbit_altitude     = args.alt * 1000,
        periapsis_altitude = -50_000,
        burn_events        = burn_events,
    )

    if args.csv:
        export_csv(history, args.csv)


# ─── Quick demo when run directly ────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        main()
    else:
        # Default demo: 20t payload, 100t main prop, landing burn at 500m
        print("Running demo scenario (no args supplied)...")
        print("  Use --help to see all options.\n")

        vehicle = Vehicle(
            payload_mass    = float(sys.argv[1]),   # 20 tonnes
            main_propellant = float(sys.argv[2]),  # 100 tonnes in main tanks
        )

        burns = [
            BurnEvent(
                thrust           = 3 * 2_745_862,  # 3 engines × 2,745,862 N = 8,237,586 N
                target_landing_v = 5.0,            # target ≤ 5 m/s at touchdown
            )
        ]

        history = run_simulation(
            vehicle           = vehicle,
            orbit_altitude    = 300_000,
            periapsis_altitude= -50_000,
            burn_events       = burns,
        )

        export_csv(history, "demo_reentry.csv")