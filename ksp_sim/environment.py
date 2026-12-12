"""Episode environment: start distribution, curriculum, observations, rewards, stepping.

Model-agnostic: `model` is any callable mapping a (1, OBS_DIM) float32 batch to
`(mu, value)`. No deep-learning framework is imported here.
"""

import math
import os

import numpy as np

from ksp_sim.controls import action_to_controls, gaussian_log_prob_np, sample_action
from ksp_sim.mathutil import wrap_pi
from ksp_sim.planet import Planets
from ksp_sim.reward import ATMOSPHERE_MODES, orbital_reward
from ksp_sim.rocket import Rocket
from ksp_sim.vehicle import PAYLOAD_KG, build_stack


def curriculum_progress(mean_step_reward, reward_scale: float = 0.8) -> float:
    """0.0 (fresh) -> 1.0 (competent), used to widen the start distribution and shrink noise.

    The signal is the mean reward **per step**, not the episode return. Return conflates
    competence with episode length, and driving the curriculum with it creates a delayed
    negative feedback loop: hard start -> low return -> easy start -> high return -> hard
    start, which oscillates forever without the policy improving. The training loop also
    ratchets this signal so it never regresses.
    """
    if mean_step_reward is None or not np.isfinite(mean_step_reward):
        return 0.0
    return float(np.clip(mean_step_reward / reward_scale, 0.0, 1.0))


def exploration_sigma(mean_step_reward, sigma_hi: float = 0.12, sigma_lo: float = 0.03) -> float:
    """Exploration noise on the action.

    Keep this small. A full-throttle step is ~15 m/s of delta-v and circularising from the
    hardest start costs ~457 m/s, so the rocket has roughly twenty times the authority the
    task needs. At sigma=0.30 the noise alone burns thousands of m/s over an episode and
    every trajectory escapes, no matter what the mean says — which is exactly what the first
    actor-critic run did. Precision matters here far more than exploration breadth.
    """
    p = curriculum_progress(mean_step_reward)
    return float(sigma_hi + (sigma_lo - sigma_hi) * p)


def start_velocity_factor(mean_step_reward, rng) -> float:
    """Fraction of circular velocity at the start. Easy = near 1.0, hard = 0.80."""
    p = curriculum_progress(mean_step_reward)
    lo = 0.98 - 0.18 * p
    return float(rng.uniform(lo, 1.02))


def start_altitude_noise_m(mean_step_reward, rng, target_alt_m: float) -> float:
    p = curriculum_progress(mean_step_reward)
    cap = target_alt_m * (0.02 + 0.18 * p)
    return float(rng.uniform(-cap, cap))


def fixed_start_state(planet, start_alt_m: float, other_apsis_alt_m: float = None):
    """Position and velocity for a horizontal start at `start_alt_m`, on the orbit whose other
    apsis is at `other_apsis_alt_m` (None: circular). Vis-viva with both apsides known:
    v^2 = 2 mu r2 / (r1 (r1 + r2))."""
    r1 = planet.radius_m + float(start_alt_m)
    r2 = r1 if other_apsis_alt_m is None else planet.radius_m + float(other_apsis_alt_m)
    v0 = math.sqrt(2.0 * planet.gravitational_parameter * r2 / (r1 * (r1 + r2)))
    return np.array([r1, 0.0]), np.array([0.0, v0])


def is_stable_orbit(ship, planet) -> bool:
    """Bound (e < 1, so the apoapsis is finite) with the whole orbit above the atmosphere, and
    not crashed. An escape trajectory also has a finite periapsis above the atmosphere: the
    eccentricity check is what rules it out."""
    return bool(
        not ship.crashed
        and np.isfinite(ship.eccentricity) and ship.eccentricity < 1.0
        and np.isfinite(ship.r_apoapsis)
        and np.isfinite(ship.r_periapsis)
        and ship.r_periapsis > planet.radius_m + planet.altitude_cutoff_m
    )


def is_on_target(ship, planet, target_alt_m: float, band_m: float = 5.0e3) -> bool:
    """Gate 0a's criterion (`ROADMAP.md`): a stable orbit with both apsides within `band_m` of
    the target altitude. `is_stable_orbit` alone also accepts an orbit far above the target:
    taper seed 2 in #27 flew 8/8 "stable" orbits at 119-200 km periapsis (#36)."""
    if not is_stable_orbit(ship, planet):
        return False
    r_target = planet.radius_m + target_alt_m
    return bool(abs(ship.r_apoapsis - r_target) <= band_m and abs(ship.r_periapsis - r_target) <= band_m)


class Environment(object):
    OBS_DIM = 11

    def __init__(self, **kwargs):
        self.reset(**kwargs)

    # ------------------------------------------------------------------ setup
    def reset(
        self,
        model=None,
        going_to_orbit: bool = False,
        dt: float = 1.0,
        max_steps: int = 3000,
        target_alt_m: float = 75.0e3,
        reinforcement_learning: bool = True,
        progress_signal=None,
        sigma: float = None,
        sigma_lo: float = 0.03,
        start_alt_m: float = None,
        start_other_apsis_alt_m: float = None,
        reward_k_scale: float = 1.0,
        decay_is_crash: bool = False,
        atmosphere_reward: str = "none",
        seed: int = None,
        record_table: bool = False,
        max_pitch_rate_dps: float = 5.0,
        reaction_wheel_torque_nm: float = 100.0e3,
        epoch: int = 0,
        episode: int = 0,
        checkpoint_folder: str = "",
    ):
        self.rng = np.random.default_rng(seed)
        self.model = model
        self.going_to_orbit = going_to_orbit
        self.reinforcement_learning = reinforcement_learning
        self.dt = dt
        self.max_steps = max_steps
        self.t = 0.0
        self.step_index = 0
        self.epoch = epoch
        self.episode = episode
        self.checkpoint_folder = checkpoint_folder
        self.record_table = record_table
        self.progress_signal = progress_signal
        # sigma_lo is the noise once the curriculum is complete (TrainConfig.sigma_lo); an
        # explicit sigma (evaluation: 0) overrides the schedule.
        self.sigma = (exploration_sigma(progress_signal, sigma_lo=sigma_lo) if sigma is None
                      else float(sigma))
        self.reward_k_scale = float(reward_k_scale)
        self.decay_is_crash = bool(decay_is_crash)
        if atmosphere_reward not in ATMOSPHERE_MODES:
            raise ValueError(f"atmosphere_reward must be one of {ATMOSPHERE_MODES}, not {atmosphere_reward!r}")
        self.atmosphere_reward = atmosphere_reward

        self.planet = Planets.Kerbin.value
        self.target_alt_m = target_alt_m
        self.target_orbital_vel_mps = self.planet.orbital_velocity_mps(self.target_alt_m)

        # --- vehicle: 3 towers of Twin Boar + 2x Jumbo-64 + X200-32, lifting a 10 t payload to
        # LKO. Parts, stages and what gets dropped are in `ksp_sim.vehicle.build_stack`.
        self.towers, part_list, cross_section_list = build_stack()

        if self.going_to_orbit:
            # on the pad: at rest, engines off, pointing straight up
            position_m = np.array([self.planet.radius_m, 0.0])
            velocity_mps = np.array([0.0, 0.0])
        elif start_alt_m is not None:
            # a fixed start, no curriculum: horizontal at `start_alt_m`, which is one apsis; the
            # other is at `start_other_apsis_alt_m` (the same altitude when None: circular).
            # Apoapsis 75 km with the other apsis at 0 km is the grazing start (#28).
            position_m, velocity_mps = fixed_start_state(self.planet, start_alt_m, start_other_apsis_alt_m)
        else:
            alt0 = self.target_alt_m + start_altitude_noise_m(progress_signal, self.rng, self.target_alt_m)
            alt0 = max(alt0, 5.0e3)
            v_circ = self.planet.orbital_velocity_mps(altitude_m=alt0)
            v0 = v_circ * start_velocity_factor(progress_signal, self.rng)
            position_m = np.array([self.planet.radius_m + alt0, 0.0])
            velocity_mps = np.array([0.0, v0])

        self.ship = Rocket(
            mass_kg=PAYLOAD_KG,
            cross_section_list=cross_section_list,
            part_list=part_list,
            position_m=position_m,
            velocity_mps=velocity_mps,
            acceleration_mps2=np.array([0.0, 0.0]),
            planet=self.planet,
            max_pitch_rate_dps=max_pitch_rate_dps,
            reaction_wheel_torque_nm=reaction_wheel_torque_nm,
        )
        self.ship.target_alt_m = self.target_alt_m
        self.ship.throttle = 0.0
        self.ship.thrust_angle = 0.0
        self.ship.pitch_rate_radps = 0.0

        # --- episode buffers
        self.episode_observations = []
        self.episode_actions = []
        self.episode_log_probs = []
        self.episode_values = []
        self.episode_rewards = []
        self.final_obs = None
        self.bootstrap = False
        self.episode_cumulated_rewards = 0.0
        self.step_reward = 0.0
        self.terminated_reason = None
        self.max_alt = self.ship.current_alt_m
        self.max_alt_t = 0.0
        self.max_vel = self.ship.norm_velocity_mps
        self.max_vel_t = 0.0

        self.reset_table()
        self.calculate_current_observations()
        return self.obs

    # ------------------------------------------------------------ observation
    def calculate_current_observations(self):
        """Fixed length (`OBS_DIM`) in every branch, finite, and roughly O(1) in magnitude."""
        if self.ship.crashed:
            self.obs = np.zeros(self.OBS_DIM, dtype=float)
            return

        ship, planet = self.ship, self.planet
        a_target = planet.radius_m + self.target_alt_m
        a = ship.semi_major_axis_m if np.isfinite(ship.semi_major_axis_m) else 10.0 * a_target
        ecc = ship.eccentricity if np.isfinite(ship.eccentricity) else 1.0
        rp = ship.r_periapsis if np.isfinite(ship.r_periapsis) else 0.0
        ra = ship.r_apoapsis if np.isfinite(ship.r_apoapsis) else 10.0 * a_target
        fuel0 = ship.initial_fuel_mass_kg if ship.initial_fuel_mass_kg > 0 else 1.0

        self.obs = np.array(
            [
                np.clip((ship.current_alt_m - self.target_alt_m) / self.target_alt_m, -5.0, 5.0),
                np.clip(ship.velocity_r_fi_mps[0] / self.target_orbital_vel_mps, -5.0, 5.0),
                np.clip(ship.velocity_r_fi_mps[1] / self.target_orbital_vel_mps, -5.0, 5.0),
                math.sin(ship.thrust_angle),
                math.cos(ship.thrust_angle),
                np.clip(ship.pitch_rate_radps / max(ship.max_pitch_rate_radps, 1e-9), -1.5, 1.5),
                np.clip(ship.total_fuel_mass_kg / fuel0, 0.0, 1.0),
                np.clip(ship.total_mass_kg / max(ship.initial_total_mass_kg, 1.0), 0.0, 2.0),
                np.clip(ecc, 0.0, 2.0),
                np.clip((a - a_target) / a_target, -5.0, 5.0),
                np.clip((rp - planet.radius_m) / self.target_alt_m, -5.0, 5.0),
            ],
            dtype=float,
        )
        # never hand a NaN to the network
        self.obs = np.nan_to_num(self.obs, nan=0.0, posinf=5.0, neginf=-5.0)

    # ---------------------------------------------------------------- rewards
    # Weights. The orbital term is meant to dominate; the rest are nudges.
    W_ORBITAL = 1.0
    W_FUEL = 1.0e-2
    W_ALIVE = 5.0e-3
    CRASH_PENALTY = -5.0

    def calculate_rewards(self):
        ship = self.ship
        orb = orbital_reward(
            r_apoapsis=ship.r_apoapsis,
            r_periapsis=ship.r_periapsis,
            planet_radius_m=self.planet.radius_m,
            target_alt_m=self.target_alt_m,
            k_scale=self.reward_k_scale,
            atmosphere=self.atmosphere_reward,
            atmosphere_m=self.planet.altitude_cutoff_m,
        )
        fuel0 = ship.initial_fuel_mass_kg if ship.initial_fuel_mass_kg > 0 else 1.0
        fuel_frac = np.clip(ship.total_fuel_mass_kg / fuel0, 0.0, 1.0)

        self.orbital_reward_value = orb
        # the fuel bonus is GATED on orb: ungated, "sit on the pad with full tanks" scores
        # better than a launch attempt, which is a local optimum the agent will happily find
        self.step_reward = self.W_ORBITAL * orb + self.W_FUEL * fuel_frac * orb + self.W_ALIVE

        if ship.crashed:
            self.step_reward += self.CRASH_PENALTY

    # ------------------------------------------------------------------- step
    def policy_forward(self, obs):
        """One deterministic forward pass. No GradientTape here: v18 opened one per step and
        discarded it, which is where most of the memory went."""
        mu, value = self.model(obs[np.newaxis].astype("float32"), training=False)
        return np.asarray(mu)[0].astype(float), float(np.asarray(value)[0, 0])

    def flight_step(self):
        if self.reinforcement_learning and self.model is not None:
            mu, value = self.policy_forward(self.obs)
            if self.sigma > 0.0:
                action = sample_action(mu, self.sigma, self.rng)
                log_prob = float(np.sum(gaussian_log_prob_np(mu, self.sigma, action)))
            else:
                # deterministic evaluation: act on the mean; a zero-width Gaussian has no
                # finite log-density, and nothing trains on these steps anyway
                action = np.clip(np.asarray(mu, dtype=float).reshape(-1), 0.0, 1.0)
                log_prob = 0.0

            self.episode_observations.append(self.obs.copy())
            self.episode_actions.append(action.copy())
            self.episode_log_probs.append(log_prob)
            self.episode_values.append(value)

            throttle, pitch_rate = action_to_controls(action)
            self.ship.throttle = throttle
            self.ship.command_pitch_rate(pitch_rate, self.dt)

        self.ship.make_force_iteration(dt=self.dt, planet=self.planet)
        self.calculate_current_observations()
        self.calculate_rewards()
        self.get_max_params()

    def get_max_params(self):
        if self.ship.current_alt_m >= self.max_alt:
            self.max_alt = self.ship.current_alt_m
            self.max_alt_t = self.t
        if self.ship.norm_velocity_mps >= self.max_vel:
            self.max_vel = self.ship.norm_velocity_mps
            self.max_vel_t = self.t

    def simulate_flight(self, verbose: bool = False):
        for step in range(self.max_steps):
            self.step_index = step
            self.flight_step()

            self.episode_rewards.append(self.step_reward)
            self.episode_cumulated_rewards += self.step_reward
            self.t = round(self.t + self.dt, 6)

            if self.record_table:
                self.add_table_row()

            if self.ship.crashed:
                self.terminated_reason = "crashed"
                break
            if self.ship.current_alt_m > 10.0 * self.target_alt_m:
                # Terminal at value 0, without a penalty, and a deliberate boundary (#31). Out
                # here the orbital reward is ~0. It stays ~0 for good on an unbound trajectory.
                # A bound orbit whose apoapsis passes this line would come back, and a burn at
                # periapsis could still circularise it. For a 75 km target we do not want the
                # policy out here at all.
                self.terminated_reason = "escaped"
                break
        else:
            self.terminated_reason = "timeout"
            if self.decay_is_crash and not is_stable_orbit(self.ship, self.planet):
                # An episode that runs out of steps on an orbit that is not stable (bound, with
                # its periapsis above the atmosphere) ends as a crash would: the crash penalty
                # on its last step, and no future from the critic. Without this, a periapsis at
                # 69 km and one at 71 km differ by ~0.002 a step (FINDINGS C1 link 10), and the
                # critic's bootstrap, ~100, is paid to both.
                self.terminated_reason = "decaying"
                self.episode_rewards[-1] += self.CRASH_PENALTY
                self.episode_cumulated_rewards += self.CRASH_PENALTY

        self.final_obs = self.obs.copy()
        # Only the step limit is a truncation, whose future the critic supplies. A crash and an
        # escape are terminal (value 0). An escape's true future reward is ~W_ALIVE / (1 - gamma),
        # about 0.5, but bootstrapping it from a critic that has rarely seen such states valued
        # it at 15-44 in #27's runs and paid the policy to leave (#31).
        self.bootstrap = self.terminated_reason == "timeout"
        self.max_t = self.t
        if verbose:
            print(
                f"  ep {self.episode:3d} | {self.terminated_reason:8s} | steps {len(self.episode_rewards):5d} "
                f"| return {self.episode_cumulated_rewards:9.2f} "
                f"| alt {self.ship.current_alt_m/1e3:7.1f} km "
                f"| ra/rp {self.ship.r_apoapsis/1e3:7.1f}/{self.ship.r_periapsis/1e3:7.1f} km "
                f"| e {self.ship.eccentricity:5.3f}"
            )
        return self.episode_cumulated_rewards

    # ------------------------------------------------------------------ table
    def reset_table(self):
        self.table_field_names = [
            "Time [s]", "dt r [u]", "cum r [u]", "R [m]", "phi [deg]",
            "V [m/s]", "Vr [m/s]", "Vphi [m/s]", "Ra [km]", "Rp [km]", "e",
            "Throttle", "Thrust phi [deg]", "TWR", "Alt [m]", "Fuel [u]", "Mass [kg]",
            "Off prograde [deg]", "dV left [m/s]",
        ]
        self.rows = []
        self.row_phases = []   # the mission controller's phase per row, None without one

    def add_table_row(self):
        """Record the current state. Called every step when `record_table` is on: it used to
        be every 5 s, which hid the 0.5 s correction burns the plots are meant to show (#19)."""
        s = self.ship
        prograde = math.atan2(s.velocity_r_fi_mps[1], s.velocity_r_fi_mps[0])
        self.rows.append(
            [
                self.t, self.step_reward, self.episode_cumulated_rewards,
                s.position_r_fi_m[0], s.position_r_fi_m[1],
                s.norm_velocity_mps, s.velocity_r_fi_mps[0], s.velocity_r_fi_mps[1],
                s.r_apoapsis / 1e3, s.r_periapsis / 1e3, s.eccentricity,
                s.throttle, math.degrees(s.thrust_angle), s.current_throttled_twr_u,
                s.current_alt_m, s.total_lf_u + s.total_ox_u, s.total_mass_kg,
                math.degrees(wrap_pi(s.thrust_angle - prograde)), s.dv_remaining_mps(self.planet),
            ]
        )
        self.row_phases.append(getattr(s, "mission_phase", None))

    def print_table(self, max_rows: int = 40):
        """v18 printed every recorded row of every episode of every epoch, which is millions
        of lines. This sub-samples."""
        from prettytable import PrettyTable

        table = PrettyTable()
        table.field_names = self.table_field_names
        table.float_format = ".2"
        table.align = "r"
        stride = max(1, len(self.rows) // max_rows)
        for row in self.rows[::stride]:
            table.add_row(row)
        print(table)

    def plot_graphs(self, save: bool = False, show: bool = True):
        """Draw the recorded episode (see `ksp_sim.flightplot`). In a notebook it displays the
        figure; `save` also writes it into the checkpoint folder. Returns the figure when
        `show` is False, for the caller to save or close."""
        import matplotlib.pyplot as plt

        from ksp_sim.flightplot import draw_flight

        if not self.rows:
            print("Nothing recorded: pass record_table=True to reset().")
            return None
        fig = draw_flight(self, plt.figure(figsize=(21, 11)))
        if save and self.checkpoint_folder:
            os.makedirs(self.checkpoint_folder, exist_ok=True)
            fig.savefig(f"{self.checkpoint_folder}/{self.epoch:04d}_{self.episode:03d}.png",
                        dpi=80, bbox_inches="tight")
        if not show:
            return fig
        plt.show()
        plt.close(fig)
        return None
