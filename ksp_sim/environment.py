"""Episode environment: start distribution, curriculum, observations, rewards, stepping.

Model-agnostic: `model` is any callable mapping a (1, OBS_DIM) float32 batch to
`(mu, value)`. No deep-learning framework is imported here.
"""

import math
import os

import numpy as np

from ksp_sim.controls import action_to_controls, gaussian_log_prob_np, sample_action
from ksp_sim.parts import engine_boar, ft_Jumbo_64, ft_x200_32
from ksp_sim.planet import Planets
from ksp_sim.reward import orbital_reward
from ksp_sim.rocket import Rocket

from copy import deepcopy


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
        self.sigma = exploration_sigma(progress_signal) if sigma is None else float(sigma)

        self.planet = Planets.Kerbin.value
        self.target_alt_m = target_alt_m
        self.target_orbital_vel_mps = self.planet.orbital_velocity_mps(self.target_alt_m)

        # --- vehicle: 3x Twin Boar + 6x Jumbo-64 + 3x X200-32, lifting a 10 t payload to LKO.
        # Stage numbers set the draw order (highest first) and what gets dropped:
        #   stage 2  X200-32   drained first, jettisoned when dry
        #   stage 1  Jumbo-64  drained next,  jettisoned when dry
        #   stage 0  Twin Boar integrated propellant, never dropped (it is the engine)
        # This assumes crossfeed into the engine cluster, which is what fuel lines do. If your
        # actual craft stages differently, change the `stage` values here to match; nothing
        # else depends on the layout.
        engines = [deepcopy(engine_boar) for _ in range(3)]
        for e in engines:
            e.stage, e.jettison_when_empty = 0, False

        jumbos = [deepcopy(ft_Jumbo_64) for _ in range(6)]
        for t in jumbos:
            t.stage, t.jettison_when_empty = 1, True

        x200s = [deepcopy(ft_x200_32) for _ in range(3)]
        for t in x200s:
            t.stage, t.jettison_when_empty = 2, True

        part_list = engines + jumbos + x200s
        cross_section_list = list(engines)  # only the three engine stacks face the airflow

        if self.going_to_orbit:
            # on the pad: at rest, engines off, pointing straight up
            position_m = np.array([self.planet.radius_m, 0.0])
            velocity_mps = np.array([0.0, 0.0])
        else:
            alt0 = self.target_alt_m + start_altitude_noise_m(progress_signal, self.rng, self.target_alt_m)
            alt0 = max(alt0, 5.0e3)
            v_circ = self.planet.orbital_velocity_mps(altitude_m=alt0)
            v0 = v_circ * start_velocity_factor(progress_signal, self.rng)
            position_m = np.array([self.planet.radius_m + alt0, 0.0])
            velocity_mps = np.array([0.0, v0])

        self.ship = Rocket(
            mass_kg=10.0e3,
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

            if self.record_table and step % max(1, int(round(5.0 / self.dt))) == 0:
                self.add_table_row()

            if self.ship.crashed:
                self.terminated_reason = "crashed"
                break
            if self.ship.current_alt_m > 10.0 * self.target_alt_m:
                self.terminated_reason = "escaped"  # truncation, not a failure: no penalty
                break
        else:
            self.terminated_reason = "timeout"

        self.final_obs = self.obs.copy()
        # a crash is terminal (value 0); a step-limit or altitude-limit cut-off is not
        self.bootstrap = self.terminated_reason != "crashed"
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
        ]
        self.rows = []

    def add_table_row(self):
        s = self.ship
        self.rows.append(
            [
                self.t, self.step_reward, self.episode_cumulated_rewards,
                s.position_r_fi_m[0], s.position_r_fi_m[1],
                s.norm_velocity_mps, s.velocity_r_fi_mps[0], s.velocity_r_fi_mps[1],
                s.r_apoapsis / 1e3, s.r_periapsis / 1e3, s.eccentricity,
                s.throttle, math.degrees(s.thrust_angle), s.current_throttled_twr_u,
                s.current_alt_m, s.total_lf_u + s.total_ox_u, s.total_mass_kg,
            ]
        )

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

    def plot_graphs(self, save: bool = False):
        import matplotlib.pyplot as plt

        if not self.rows:
            print("Nothing recorded: pass record_table=True to reset().")
            return
        data = np.array(self.rows, dtype=float)
        t, cum_r = data[:, 0], data[:, 2]
        r, phi = data[:, 3], np.deg2rad(data[:, 4])
        ra_km, rp_km, ecc = data[:, 8], data[:, 9], data[:, 10]
        throttle, thrust_phi = data[:, 11], data[:, 12]
        alt_km = data[:, 14] / 1e3

        fig, (ax, alt_plot, misc_plot) = plt.subplots(1, 3, figsize=(21, 6))

        from matplotlib.patches import Circle

        pr = self.planet.radius_m
        px, py = r * np.cos(phi), r * np.sin(phi)
        lim = max(np.max(r), pr + self.target_alt_m) * 1.2
        ax.set_xlim([-lim, lim]); ax.set_ylim([-lim, lim]); ax.set_aspect("equal")
        ax.add_patch(Circle((0, 0), pr, color="tab:blue", alpha=0.6))
        ax.add_patch(Circle((0, 0), pr + self.target_alt_m, fill=False, ls="--", ec="red", alpha=0.6))
        ax.plot(px, py, "g-", lw=1.0, label="trajectory")
        ax.set_title(f"Trajectory ({self.terminated_reason})"); ax.legend(); ax.grid(alpha=0.3)

        alt_plot.plot(t, alt_km, "k-", label="altitude")
        alt_plot.plot(t, ra_km - pr / 1e3, color="purple", label="apoapsis alt")
        alt_plot.plot(t, rp_km - pr / 1e3, color="orange", label="periapsis alt")
        alt_plot.axhline(self.target_alt_m / 1e3, color="red", ls=":", label="target")
        alt_plot.set_ylim([-50, max(200, self.target_alt_m / 1e3 * 3)])
        alt_plot.set_title("Orbital parameters [km]"); alt_plot.legend(); alt_plot.grid(alpha=0.3)

        misc_plot.plot(t, throttle, "g-", label="throttle [%]")
        misc_plot.plot(t, thrust_phi, "b-", label="thrust angle [deg]")
        twin = misc_plot.twinx()
        twin.plot(t, ecc, "r-", label="eccentricity")
        twin.plot(t, cum_r / max(1.0, np.max(np.abs(cum_r))) , "m--", label="return (scaled)")
        misc_plot.set_title("Controls"); misc_plot.grid(alpha=0.3)
        lines, labels = misc_plot.get_legend_handles_labels()
        l2, lab2 = twin.get_legend_handles_labels()
        twin.legend(lines + l2, labels + lab2, loc="best")

        fig.tight_layout()
        if save and self.checkpoint_folder:
            os.makedirs(self.checkpoint_folder, exist_ok=True)
            fig.savefig(f"{self.checkpoint_folder}/{self.epoch:04d}_{self.episode:03d}.png", dpi=80)
        plt.show()
        plt.close("all")
