"""The vehicle: mass bookkeeping, thrust, gimbal-derived steering authority, staging,
orbital elements and the integrator."""

import math

import numpy as np

from ksp_sim.constants import liquid_fuel_density_kgpu, oxidizer_density_kgpu, standard_gravity_mps2
from ksp_sim.mathutil import cross2d, norm2, normalize, wrap_pi
from ksp_sim.parts import FuelTank, RocketMotor, mass_state_version
from ksp_sim.physics import drag_mps2
from ksp_sim.planet import Planet

import statistics


class Rocket(object):
    def __init__(
        self,
        mass_kg: float,
        cross_section_list: list,
        part_list: list,
        position_m: np.array,
        velocity_mps: np.array,
        acceleration_mps2: np.array,
        planet: Planet,
        max_pitch_rate_dps: float = 5.0,
        vehicle_length_m: float = 22.0,
        reaction_wheel_torque_nm: float = 100.0e3,
    ):
        self.crashed = False
        self.mass_kg = mass_kg  # payload / structure not modelled as parts
        self.cross_section_list = list(cross_section_list)
        # Replace `part_list` to change the parts (staging does); the engine and tank lists are
        # cached until it is replaced or changes length, so an in-place swap would leave them stale.
        self.part_list = list(part_list)

        # copy(): never alias the caller's arrays
        self.position_m = np.asarray(position_m, dtype=float).copy()
        self.velocity_mps = np.asarray(velocity_mps, dtype=float).copy()
        self.acceleration_mps2 = np.asarray(acceleration_mps2, dtype=float).copy()

        self._throttle = 0.0
        # --- attitude. The agent commands a PITCH RATE, exactly as it commands throttle
        # rather than speed. The attitude it integrates is INERTIAL (#8): `attitude_rad` is the
        # thrust direction's angle in the planet-centred frame, the same frame as position and
        # velocity. With no turn rate the vehicle keeps that direction while it moves round the
        # planet, so its angle from local vertical drifts at the orbital rate (v_t / r, about
        # 0.19 deg/s at 75 km). Until #8, the integrated angle was measured from local
        # vertical, and a vehicle commanding zero rate turned with the local vertical for free.
        # `thrust_angle` (from local vertical, +pi/2 = prograde) is derived from it below.
        self._planet = planet
        self.attitude_rad = 0.0
        self.thrust_angle = 0.0          # [rad] from local vertical; sets `attitude_rad`
        self.pitch_rate_radps = 0.0      # current turn rate, inertial
        self.max_pitch_rate_radps = math.radians(max_pitch_rate_dps)
        # Angular authority is NOT a constant: it comes from the engine gimbal and the
        # reaction wheels, divided by a moment of inertia that falls as tanks empty and
        # stages drop. See `max_pitch_accel_radps2` below.
        self.vehicle_length_m = vehicle_length_m
        self.reaction_wheel_torque_nm = reaction_wheel_torque_nm
        self.launched = False

        self.total_mass_kg = 0.0
        self.total_dry_mass_kg = 0.0
        self.total_fuel_mass_kg = 0.0
        self.total_lf_u = 0.0
        self.total_ox_u = 0.0
        self.total_lf_consumed_u = 0.0
        self.total_ox_consumed_u = 0.0
        self.staged_mass_kg = 0.0
        # Delta-v spent: the thrust acceleration the integrator applied, summed over both
        # half-kicks of every step (#42). Unlike a difference of `dv_remaining_mps`, it does not
        # depend on what the stack is assumed to drop.
        self.thrust_acceleration_mps2 = 0.0
        self.dv_spent_mps = 0.0
        self.throttled_lf_consumption_u = 0.0
        self.throttled_ox_consumption_u = 0.0

        self.current_alt_m = 0.0
        self.target_alt_m = 0.0
        self.current_experienced_gravity_mps2 = 0.0
        self.current_experienced_air_density = 0.0
        self.current_experienced_air_drag_mps2 = 0.0
        self.current_total_thrust_n = 0.0
        self.current_throttled_thrust_n = 0.0
        self.current_total_twr_u = 0.0
        self.current_throttled_twr_u = 0.0

        self.position_r_fi_m = np.array([0.0, 0.0])
        self.velocity_r_fi_mps = np.array([0.0, 0.0])
        self.r_apoapsis = float("nan")
        self.r_periapsis = float("nan")
        self.semi_major_axis_m = float("nan")
        self.eccentricity = float("nan")

        self.calculate_average_drag_coefficient()
        self.calculate_total_cross_section()
        self.calculate_properties(planet=planet)
        self.calculate_ra_rp(planet=planet)

        self.initial_total_mass_kg = self.total_mass_kg
        self.initial_fuel_mass_kg = self.total_fuel_mass_kg
        self.initial_dv_mps = self.dv_remaining_mps(planet=planet)
        self.launched = self.current_alt_m > 1.0

    # ---------------------------------------------------------------- geometry
    def calculate_total_cross_section(self):
        self.total_cross_section_m2 = sum(part.cross_section_m2 for part in self.cross_section_list)

    def calculate_average_drag_coefficient(self):
        drags = [part.drag for part in self.cross_section_list if part.drag is not None]
        self.average_drag_coefficient = statistics.mean(drags) if drags else 0.0

    def __getstate__(self):
        """Pickle and copy without the caches: `_mass_key` holds this process's mass-state
        version, which another process's counter could match by chance. They are rebuilt on
        first use, with the values the sums give."""
        state = self.__dict__.copy()
        for key in ("_mass_key", "_part_lists_cache", "_altitude_cache"):
            state.pop(key, None)
        return state

    # ------------------------------------------------------------ planet frame
    # The `_r_rel`/`_r` arguments let `calculate_properties` compute the planet-relative
    # position and its length once for all three; the values are the ones each would compute.
    def calculate_relative_altitude_m(self, planet: Planet, _r=None):
        if _r is None:
            _r = norm2(self.position_m - planet.position_m)
        self.current_alt_m = _r - planet.radius_m

    def calculate_position_r_fi_m(self, planet: Planet, _r_rel=None, _r=None):
        r_rel = self.position_m - planet.position_m if _r_rel is None else _r_rel
        pos_r = norm2(r_rel) if _r is None else _r
        pos_fi = math.degrees(math.atan2(r_rel[1], r_rel[0]))  # atan2, not arcsin: full 360 deg
        self.position_r_fi_m = np.array([pos_r, pos_fi])

    def calculate_velocity_r_fi_mps(self, planet: Planet, _r_rel=None, _r=None):
        r_rel = self.position_m - planet.position_m if _r_rel is None else _r_rel
        v_rel = self.velocity_mps - planet.velocity_mps
        r = norm2(r_rel) if _r is None else _r
        if r <= 0.0:
            self.velocity_r_fi_mps = np.array([0.0, 0.0])
            return
        self.velocity_r_fi_mps = np.array(
            [
                (r_rel[0] * v_rel[0] + r_rel[1] * v_rel[1]) / r,  # radial
                (r_rel[0] * v_rel[1] - r_rel[1] * v_rel[0]) / r,  # tangential
            ]
        )

    @property
    def norm_velocity_mps(self) -> float:
        return norm2(self.velocity_mps)

    # --------------------------------------------------------------- inventory
    def _part_lists(self):
        """The engines and tanks in `part_list`, in its order, rebuilt only when `part_list` is
        replaced or changes length (staging replaces it)."""
        cache = getattr(self, "_part_lists_cache", None)
        if cache is None or cache[0] is not self.part_list or cache[1] != len(self.part_list):
            cache = (self.part_list, len(self.part_list),
                     [p for p in self.part_list if isinstance(p, RocketMotor)],
                     [p for p in self.part_list if isinstance(p, FuelTank)])
            self._part_lists_cache = cache
        return cache

    @property
    def engine_list(self):
        return self._part_lists()[2]

    @property
    def fuel_tank_list(self):
        return self._part_lists()[3]

    def calculate_total_mass_kg(self):
        self.total_mass_kg = self.mass_kg + sum(p.total_mass_kg for p in self.part_list)

    def calculate_total_lf_u(self):
        self.total_lf_u = sum(t.lf_u for t in self.fuel_tank_list)

    def calculate_total_ox_u(self):
        self.total_ox_u = sum(t.ox_u for t in self.fuel_tank_list)

    def calculate_total_fuel_mass_kg(self):
        self.total_fuel_mass_kg = (
            self.total_lf_u * liquid_fuel_density_kgpu + self.total_ox_u * oxidizer_density_kgpu
        )

    def calculate_dry_mass_kg(self):
        self.total_dry_mass_kg = self.total_mass_kg - self.total_fuel_mass_kg

    def _recalculate_masses(self):
        # Skipped when no part's mass or contents changed and no part was added or dropped
        # since the last sums: the totals already hold what the sums would give.
        key = (mass_state_version(), self.part_list, len(self.part_list), self.mass_kg)
        last = getattr(self, "_mass_key", None)
        if last is not None and last[0] == key[0] and last[1] is key[1] and last[2:] == key[2:]:
            return
        self._mass_key = key
        self.calculate_total_lf_u()
        self.calculate_total_ox_u()
        self.calculate_total_fuel_mass_kg()
        self.calculate_total_mass_kg()
        self.calculate_dry_mass_kg()

    def dv_remaining_mps(self, planet: Planet) -> float:
        isp_list = [e.isp_vac for e in self.engine_list]
        if not isp_list or self.total_mass_kg <= 0.0 or self.total_dry_mass_kg <= 0.0:
            return 0.0
        avg_isp = statistics.mean(isp_list)
        # Isp x standard gravity is the exhaust velocity; the planet's own gravity does not enter (#48)
        return avg_isp * standard_gravity_mps2 * math.log(self.total_mass_kg / self.total_dry_mass_kg)

    # ---------------------------------------------------------------- throttle
    def set_throttle(self, v: float):
        v = float(v)
        if v > 100.0 or v < 0.0:
            raise ValueError(f"Throttle value {v} was not between 0.0 and 100.0")
        self._throttle = v
        for e in self.engine_list:
            e.throttle = v

    def get_throttle(self) -> float:
        return self._throttle

    throttle = property(fset=set_throttle, fget=get_throttle)

    @property
    def consumes_lf(self) -> bool:
        return any(e.throttle > 0.0 and e.lf_consumption_ups > 0.0 for e in self.engine_list)

    @property
    def consumes_ox(self) -> bool:
        return any(e.throttle > 0.0 and e.ox_consumption_ups > 0.0 for e in self.engine_list)

    @property
    def engines_operational(self) -> bool:
        """True when at least one throttled engine has every propellant it needs."""
        if self.crashed or self.throttle <= 0.0:
            return False
        for e in self.engine_list:
            if e.throttle <= 0.0:
                continue
            if e.lf_consumption_ups > 0.0 and self.total_lf_u <= 0.0:
                continue
            if e.ox_consumption_ups > 0.0 and self.total_ox_u <= 0.0:
                continue
            return True
        return False

    # ------------------------------------------------------------------ forces
    def calculate_current_gravity(self, planet: Planet):
        self.current_experienced_gravity_mps2 = self._altitude_terms(planet)[0]

    def calculate_experienced_air_density(self, planet: Planet):
        self.current_experienced_air_density = self._altitude_terms(planet)[1]

    def _altitude_terms(self, planet: Planet):
        """Gravity and air density at the current altitude. Both depend on the altitude alone,
        so they are kept while it is unchanged: the end of one step and the start of the next
        are at the same position."""
        cache = getattr(self, "_altitude_cache", None)
        if cache is None or cache[0] is not planet or cache[1] != self.current_alt_m:
            alt = self.current_alt_m
            cache = (planet, alt, planet.gravitational_acceleration(altitude_m=alt),
                     planet.air_density_kgpm3(altitude_m=alt))
            self._altitude_cache = cache
        return cache[2], cache[3]

    def calculate_experienced_air_drag(self, planet: Planet):
        self.current_experienced_air_drag_mps2 = drag_mps2(
            air_density_kgpm3=self.current_experienced_air_density,
            velocity_mps=self.norm_velocity_mps,
            drag_coefficient=self.average_drag_coefficient,
            cross_section_area_m2=self.total_cross_section_m2,
            mass_kg=self.total_mass_kg,
        )

    def calculate_total_thrust_n(self):
        self.current_total_thrust_n = 0.0
        if self.crashed:
            return
        for e in self.engine_list:
            if e.lf_consumption_ups > 0.0 and self.total_lf_u <= 0.0:
                continue
            if e.ox_consumption_ups > 0.0 and self.total_ox_u <= 0.0:
                continue
            self.current_total_thrust_n += e.thrust_n(air_density_kgpm3=self.current_experienced_air_density)

    def calculate_throttled_thrust_n(self):
        self.current_throttled_thrust_n = self.current_total_thrust_n * self.throttle / 100.0

    def calculate_total_twr_u(self):
        denom = self.current_experienced_gravity_mps2 * self.total_mass_kg
        self.current_total_twr_u = self.current_total_thrust_n / denom if denom > 0.0 else 0.0

    def calculate_throttled_twr_u(self):
        self.current_throttled_twr_u = self.current_total_twr_u * self.throttle / 100.0

    @property
    def moment_of_inertia_kgm2(self) -> float:
        """Uniform rod about its centre: m L^2 / 12."""
        return self.total_mass_kg * self.vehicle_length_m ** 2 / 12.0

    @property
    def gimbal_torque_nm(self) -> float:
        """Torque from vectoring the engines: the lateral component of the *throttled* thrust
        times the lever arm to the centre of mass.

        This is the sense in which the agent steers with the engines. Throttle down and the
        steering authority goes with it; run the tanks dry and only the reaction wheels are
        left. The Twin Boar gimbals 1.5 deg, so the lateral force is about 2.6% of thrust.
        """
        if not self.engines_operational:
            return 0.0
        ranges = [math.radians(e.gimbal_range_deg) for e in self.engine_list if e.gimbal_range_deg > 0.0]
        if not ranges:
            return 0.0
        return self.current_throttled_thrust_n * math.sin(max(ranges)) * (self.vehicle_length_m / 2.0)

    @property
    def control_torque_nm(self) -> float:
        """Gimbal plus reaction wheels. The wheels are what let it turn while coasting."""
        return self.gimbal_torque_nm + self.reaction_wheel_torque_nm

    @property
    def max_pitch_accel_radps2(self) -> float:
        inertia = self.moment_of_inertia_kgm2
        return self.control_torque_nm / inertia if inertia > 0.0 else 0.0

    def command_pitch_rate(self, rate_demand: float, dt: float):
        """The actual control input for the thrust vector.

        `rate_demand` is normalised to [-1, +1] and scales to +-`max_pitch_rate_radps`. The
        realised rate slews towards the demand under an angular-acceleration limit, so a
        400 t stack cannot reverse its rotation instantly. Everything is scaled by `dt`, which
        v18 did not do: its +-0.01 deg/step was a per-STEP constant, so the achievable turn
        depended on the integrator timestep rather than on the vehicle.

        The acceleration limit is now derived from gimbal torque and moment of inertia rather
        than being a fixed 5 deg/s^2, so a heavy full stack is sluggish and an empty upper
        stage is nimble -- and cutting the throttle costs most of the authority.
        """
        demand = float(np.clip(rate_demand, -1.0, 1.0)) * self.max_pitch_rate_radps
        max_delta = self.max_pitch_accel_radps2 * dt
        self.pitch_rate_radps += float(np.clip(demand - self.pitch_rate_radps, -max_delta, max_delta))
        self.attitude_rad = wrap_pi(self.attitude_rad + self.pitch_rate_radps * dt)

    @property
    def up_angle_rad(self) -> float:
        """Inertial angle of the local vertical (radially out from the planet)."""
        r = self.position_m - self._planet.position_m
        return math.atan2(float(r[1]), float(r[0]))

    @property
    def thrust_angle(self) -> float:
        """Thrust direction measured from local vertical, rotating towards prograde: 0 = up,
        +pi/2 = prograde (for an orbit that runs anticlockwise), -pi/2 = retrograde. Derived
        from the inertial `attitude_rad` and the current position, so it drifts at the orbital
        rate when the vehicle does not turn (#8)."""
        return wrap_pi(self.attitude_rad - self.up_angle_rad)

    @thrust_angle.setter
    def thrust_angle(self, angle_rad: float):
        """Point the vehicle at `angle_rad` from local vertical, here and now."""
        self.attitude_rad = wrap_pi(self.up_angle_rad + float(angle_rad))

    def thrust_versor(self, planet: Planet) -> np.ndarray:
        """Unit thrust direction, from the inertial attitude: it does not turn with the local
        vertical during a step (#8). `planet` is kept for the call signature."""
        return np.array([math.cos(self.attitude_rad), math.sin(self.attitude_rad)])

    def calculate_total_acceleration_mps2(self, planet: Planet, dt: float = 0.0):
        up = normalize(self.position_m - planet.position_m)
        # normalize(v) and |v| from one norm: the same values as computing each separately
        v = np.asarray(self.velocity_mps, dtype=float)
        v_mag = norm2(v)
        v_hat = np.zeros_like(v) if v_mag < 1e-12 else v / v_mag

        a_drag = self.current_experienced_air_drag_mps2
        if dt > 0.0 and v_mag > 0.0:
            a_drag = min(a_drag, v_mag / dt)  # a coarse dt must not reverse the velocity

        self.acceleration_mps2 = -self.current_experienced_gravity_mps2 * up - a_drag * v_hat

        self.thrust_acceleration_mps2 = 0.0
        if self.engines_operational and self.total_mass_kg > 0.0:
            self.thrust_acceleration_mps2 = self.current_throttled_thrust_n / self.total_mass_kg
            self.acceleration_mps2 = self.acceleration_mps2 + (
                self.thrust_acceleration_mps2 * self.thrust_versor(planet=planet))

    # -------------------------------------------------------- orbital elements
    def calculate_ra_rp(self, planet: Planet):
        """Apoapsis / periapsis RADII, eccentricity and semi-major axis.

        v18 computed `r_periapsis = a*e - a`, i.e. `-a*(1-e)`: negative for every bound
        orbit. This uses the semi-latus rectum p = h^2/mu, so rp = p/(1+e), ra = p/(1-e).
        """
        r = self.position_m - planet.position_m
        v = self.velocity_mps - planet.velocity_mps
        rr = norm2(r)
        vv = norm2(v)
        mu = planet.gravitational_parameter

        if rr <= 0.0 or mu <= 0.0:
            self.r_apoapsis = self.r_periapsis = self.semi_major_axis_m = float("nan")
            self.eccentricity = float("nan")
            return

        h = cross2d(r, v)
        # eccentricity vector e = (v x h)/mu - r_hat, with h a scalar in 2-D
        e_vec = np.array([v[1] * h / mu - r[0] / rr, -v[0] * h / mu - r[1] / rr])
        e = norm2(e_vec)
        self.eccentricity = e

        if abs(h) < 1e-9:  # purely radial trajectory: no orbit to speak of
            self.r_periapsis = 0.0
            self.r_apoapsis = rr
            energy = 0.5 * vv * vv - mu / rr
            self.semi_major_axis_m = -mu / (2.0 * energy) if energy < 0.0 else float("inf")
            return

        p = h * h / mu
        self.r_periapsis = p / (1.0 + e)
        if e < 1.0 - 1e-12:
            self.r_apoapsis = p / (1.0 - e)
            self.semi_major_axis_m = p / (1.0 - e * e)
        else:
            self.r_apoapsis = float("inf")
            self.semi_major_axis_m = float("inf")

    # ------------------------------------------------------------------ update
    def calculate_throttled_fuel_consumption_u(self, dt: float):
        self.throttled_lf_consumption_u = sum(e.throttle / 100.0 * e.lf_consumption_ups for e in self.engine_list) * dt
        self.throttled_ox_consumption_u = sum(e.throttle / 100.0 * e.ox_consumption_ups for e in self.engine_list) * dt

    def consume_fuel(self, dt: float):
        """Draw propellant from the highest stage number first.

        v18 drained every tank proportionally, so no tank ever emptied before the others and
        nothing could ever be staged away. Draining by stage lets a vehicle drop a stage once it
        is dry (`jettison_empty_stages`); the vehicle `ksp_sim` builds drops nothing (#44).
        """
        self.throttled_lf_consumption_u = 0.0
        self.throttled_ox_consumption_u = 0.0
        if not self.engines_operational:
            return

        self.calculate_throttled_fuel_consumption_u(dt=dt)
        lf_needed = self.throttled_lf_consumption_u
        ox_needed = self.throttled_ox_consumption_u

        for stage in sorted({t.stage for t in self.fuel_tank_list}, reverse=True):
            if lf_needed <= 0.0 and ox_needed <= 0.0:
                break
            tanks = [t for t in self.fuel_tank_list if t.stage == stage]
            lf_here = sum(t.lf_u for t in tanks)
            ox_here = sum(t.ox_u for t in tanks)
            for tank in tanks:
                if lf_needed > 0.0 and lf_here > 0.0:
                    take = min(tank.lf_u, lf_needed * (tank.lf_u / lf_here))
                    tank.lf_u -= take
                    self.total_lf_consumed_u += take
                if ox_needed > 0.0 and ox_here > 0.0:
                    take = min(tank.ox_u, ox_needed * (tank.ox_u / ox_here))
                    tank.ox_u -= take
                    self.total_ox_consumed_u += take
            lf_needed = max(0.0, lf_needed - lf_here)
            ox_needed = max(0.0, ox_needed - ox_here)

    def jettison_empty_stages(self):
        """Drop dry tankage. Parts flagged `jettison_when_empty` leave the vehicle once their
        whole stage is dry, which is what staging buys you: dead mass goes overboard."""
        droppable = {
            t.stage for t in self.fuel_tank_list
            if getattr(t, "jettison_when_empty", False)
        }
        for stage in droppable:
            tanks = [t for t in self.fuel_tank_list if t.stage == stage]
            if not tanks or not all(getattr(t, "jettison_when_empty", False) for t in tanks):
                continue
            if all(t.lf_u <= 1e-9 and t.ox_u <= 1e-9 for t in tanks):
                self.part_list = [p for p in self.part_list if p not in tanks]
                self.cross_section_list = [p for p in self.cross_section_list if p not in tanks]
                self.staged_mass_kg += sum(t.mass_kg for t in tanks)
                self.calculate_total_cross_section()
                self.calculate_average_drag_coefficient()
                self._recalculate_masses()

    def crash(self):
        """Mark the ship as destroyed. Mass and parts are left alone so that observations
        and dV bookkeeping stay well defined."""
        self.crashed = True
        self.throttle = 0.0
        self.pitch_rate_radps = 0.0
        self.velocity_mps = np.zeros(2, dtype=float)
        self.acceleration_mps2 = np.zeros(2, dtype=float)
        self.current_total_thrust_n = 0.0
        self.current_throttled_thrust_n = 0.0
        self.current_total_twr_u = 0.0
        self.current_throttled_twr_u = 0.0

    def calculate_properties(self, planet: Planet):
        r_rel = self.position_m - planet.position_m
        r = norm2(r_rel)
        self.calculate_relative_altitude_m(planet=planet, _r=r)
        self.calculate_position_r_fi_m(planet=planet, _r_rel=r_rel, _r=r)
        self.calculate_velocity_r_fi_mps(planet=planet, _r_rel=r_rel, _r=r)
        self.calculate_current_gravity(planet=planet)
        self.calculate_experienced_air_density(planet=planet)
        self._recalculate_masses()
        self.calculate_experienced_air_drag(planet=planet)
        self.calculate_total_thrust_n()
        self.calculate_throttled_thrust_n()
        self.calculate_total_twr_u()
        self.calculate_throttled_twr_u()

    def make_force_iteration(self, dt: float, planet: Planet):
        """One velocity-Verlet step: half a kick, a drift, the forces again at the new position,
        the other half kick.

        Position and velocity then refer to the same instant, and the error is O(dt^2), in
        powered flight as well as coasting. Semi-implicit Euler, used until #17, left the
        velocity half a step ahead of the position: a perfectly circular orbit at dt = 1 s
        read as e = 3.4e-3 with a radial velocity of up to 7.75 m/s, which the agent observed
        and the scripted controller corrected.

        The first half-kick uses the mass at the start of the step; this step's propellant is
        drawn during the drift, and the second half-kick uses the mass at the end. Drawing it
        before the first kick gave both halves the end-of-step mass, a first-order error in
        the thrust acceleration: a 60 s burn at dt = 1 s ended 3.1 m/s off. The second force
        evaluation takes gravity, air density, drag and engine thrust at the new position,
        with drag on the half-kicked velocity. Afterwards the derived quantities (gravity,
        density, TWR, acceleration) describe the end of the step, not its start.
        """
        if self.crashed:
            return

        half_dt = 0.5 * dt
        self.calculate_properties(planet=planet)
        self.calculate_total_acceleration_mps2(planet=planet, dt=dt)
        self.velocity_mps = self.velocity_mps + self.acceleration_mps2 * half_dt
        self.dv_spent_mps += self.thrust_acceleration_mps2 * half_dt

        self.position_m = self.position_m + self.velocity_mps * dt
        self.consume_fuel(dt=dt)
        self._recalculate_masses()

        self.calculate_properties(planet=planet)
        self.calculate_total_acceleration_mps2(planet=planet, dt=dt)
        self.velocity_mps = self.velocity_mps + self.acceleration_mps2 * half_dt
        self.dv_spent_mps += self.thrust_acceleration_mps2 * half_dt

        self.calculate_relative_altitude_m(planet=planet)

        # The launch pad holds the vehicle up until it actually lifts off. Without this a
        # rocket that starts on the surface "crashes" on step 1 whenever thrust < weight.
        if not self.launched:
            if self.current_alt_m > 1.0:
                self.launched = True
            elif self.current_alt_m < 0.0:
                self.position_m = normalize(self.position_m - planet.position_m) * planet.radius_m
                self.velocity_mps = np.zeros(2, dtype=float)
                self.calculate_relative_altitude_m(planet=planet)

        self.calculate_velocity_r_fi_mps(planet=planet)
        self.calculate_ra_rp(planet=planet)
        self.jettison_empty_stages()

        if self.launched and self.current_alt_m <= 0.0:
            self.crash()
