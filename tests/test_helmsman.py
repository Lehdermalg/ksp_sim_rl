"""The helmsman's executor and scripted baseline (#59, FINDINGS C5). An ordered burn is flown
exactly; the scripted helmsman must fly Gate 0a's evaluation before a learned one is trusted
(CLAUDE.md, Verification)."""

import math
import tempfile
import unittest

import numpy as np
import pytest

from ksp_sim.environment import Environment
from ksp_sim.helmsman import (CRASH_REWARD, DECISIONS_MAX, DV_DEADZONE, DV_ENCODINGS, DV_MAX_MPS, Burn,
                              HelmsmanEpisode, decode, dv_to_target_mps, encode, fly, scripted_order,
                              true_anomaly)
from tests.helpers import TARGET_ALT

HARDEST = 1.0e6


def episode(seed=0, dv_encoding="linear", decisions_max=DECISIONS_MAX, **start):
    start = start or {"start_alt_m": TARGET_ALT, "start_other_apsis_alt_m": 0.0}
    env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=seed, **start)
    return HelmsmanEpisode.from_environment(env, dv_encoding=dv_encoding, decisions_max=decisions_max)


def just_ahead(obs) -> float:
    """u0 a little past the vehicle's true anomaly, read from the observation: the order
    starts after a short coast rather than up to an orbit later."""
    return (math.atan2(obs[7], obs[8]) / (2.0 * math.pi) + 0.005) % 1.0


def alt_km(r):
    return (r - 600.0e3) / 1e3


class TestActions(unittest.TestCase):
    def test_round_trip(self):
        for burn in (Burn(math.pi, 70.0, 0.0), Burn(0.3, 412.5, math.pi), Burn(5.0, 1.0, -0.7)):
            back = decode(encode(burn))
            self.assertAlmostEqual(back.true_anomaly_rad, burn.true_anomaly_rad % (2 * math.pi), places=9)
            self.assertAlmostEqual(back.dv_mps, burn.dv_mps, places=9)
            self.assertAlmostEqual(math.cos(back.angle_rad), math.cos(burn.angle_rad), places=9)
            self.assertAlmostEqual(math.sin(back.angle_rad), math.sin(burn.angle_rad), places=9)

    def test_dead_zone_means_done(self):
        self.assertEqual(decode([0.5, DV_DEADZONE, 0.5]).dv_mps, 0.0)
        self.assertAlmostEqual(decode([0.5, 1.0, 0.5]).dv_mps, DV_MAX_MPS)

    def test_middle_of_the_box_is_apoapsis_and_prograde(self):
        b = decode([0.5, 0.5, 0.5])
        self.assertAlmostEqual(b.true_anomaly_rad, math.pi)
        self.assertAlmostEqual(b.angle_rad, 0.0)


class TestDeltaVEncoding(unittest.TestCase):
    """u1 -> delta-v (#75 review): "squared" gives small orders more of u1's range."""

    def test_linear_is_the_default_and_unchanged(self):
        for u1 in (0.0, DV_DEADZONE, 0.118, 0.5, 0.9, 1.0):
            u = [0.25, u1, 0.6]
            self.assertEqual(decode(u).dv_mps, decode(u, "linear").dv_mps)
        self.assertAlmostEqual(decode([0.5, 0.55, 0.5]).dv_mps, 500.0)
        self.assertEqual(episode().dv_encoding, "linear")

    def test_linear_encode_is_mains_arithmetic(self):
        """Bit for bit: linear `encode` groups its arithmetic as main's did (#76 review, point 1)."""
        rng = np.random.default_rng(76)
        for dv in rng.uniform(0.0, DV_MAX_MPS, 2000):
            u1 = encode(Burn(0.0, float(dv), 0.0))[1]
            self.assertEqual(u1, min(1.0, DV_DEADZONE + (1.0 - DV_DEADZONE) * float(dv) / DV_MAX_MPS))

    def test_unknown_encoding_is_refused_by_decode_and_encode(self):
        """A typo must not quietly fly the linear map (#76 review, point 2)."""
        with self.assertRaises(ValueError):
            decode([0.5, 0.5, 0.5], "sqaured")
        with self.assertRaises(ValueError):
            encode(Burn(0.0, 20.0, 0.0), "sqaured")

    def test_squared_round_trip(self):
        for burn in (Burn(math.pi, 20.0, 0.0), Burn(0.3, 412.5, math.pi), Burn(5.0, 1.0, -0.7)):
            back = decode(encode(burn, "squared"), "squared")
            self.assertAlmostEqual(back.dv_mps, burn.dv_mps, places=9)

    def test_squared_spreads_small_orders(self):
        u1_20 = DV_DEADZONE + (1.0 - DV_DEADZONE) * math.sqrt(20.0 / DV_MAX_MPS)
        self.assertAlmostEqual(u1_20, 0.227, places=3)
        self.assertAlmostEqual(decode([0.5, u1_20, 0.5], "squared").dv_mps, 20.0)
        self.assertEqual(decode([0.5, DV_DEADZONE, 0.5], "squared").dv_mps, 0.0)  # still "done"
        self.assertAlmostEqual(decode([0.5, 1.0, 0.5], "squared").dv_mps, DV_MAX_MPS)
        self.assertLess(decode([0.5, 0.5, 0.5], "squared").dv_mps, decode([0.5, 0.5, 0.5]).dv_mps)

    def test_unknown_encoding_is_refused(self):
        with self.assertRaises(ValueError):
            episode(dv_encoding="cubic")
        self.assertEqual(DV_ENCODINGS, ("linear", "squared"))

    def test_the_scripted_helmsman_flies_the_same_under_both(self):
        """It encodes with the episode's encoding, so its orders and the bar are unchanged."""
        for seed, start in ((0, {}), (424242, {"progress_signal": HARDEST}), (424249, {"progress_signal": HARDEST})):
            lin = fly(episode(seed=seed, **start), scripted_order)
            sq = fly(episode(seed=seed, dv_encoding="squared", **start), scripted_order)
            self.assertEqual(sq.outcome, lin.outcome)
            self.assertEqual(len(sq.burns), len(lin.burns))
            self.assertAlmostEqual(sq.ship.dv_spent_mps, lin.ship.dv_spent_mps, places=6)

    def test_trainer_passes_the_encoding_on(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, new_episode
        self.assertEqual(HelmsmanConfig().dv_encoding, "linear")
        self.assertEqual(new_episode("grazing", 0, dv_encoding="squared").dv_encoding, "squared")


class TestDecisionCap(unittest.TestCase):
    """The decision cap is a config value (C5, the decision-cap arm); its default stays 5."""

    def test_default_is_five(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, new_episode
        self.assertEqual(DECISIONS_MAX, 5)
        self.assertEqual(HelmsmanConfig().decisions_max, DECISIONS_MAX)
        self.assertEqual(new_episode("grazing", 0).decisions_max, DECISIONS_MAX)

    def test_trainer_passes_the_cap_on(self):
        from ksp_sim.rl.train_helmsman import new_episode
        self.assertEqual(new_episode("grazing", 0, decisions_max=10).decisions_max, 10)

    def test_cap_must_be_a_whole_number_of_at_least_one(self):
        for bad in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                episode(decisions_max=bad)

    def test_an_episode_ends_at_its_cap(self):
        for cap in (1, 5, 10):
            ep, n = episode(decisions_max=cap), 0
            while not ep.done:  # 0.1 m/s prograde just ahead: never "done", seconds apart
                ep.step([just_ahead(ep.observe()), DV_DEADZONE + 0.001, 0.5])
                n += 1
            self.assertEqual(n, cap)
            self.assertLess(ep.t, ep.episode_s)
            self.assertEqual(len(ep.burns), cap)

    def test_observation_counts_down_from_the_cap(self):
        ep = episode(decisions_max=10)
        self.assertEqual(ep.observe()[-1], 1.0)
        ep.step([just_ahead(ep.observe()), DV_DEADZONE + 0.001, 0.5])
        self.assertAlmostEqual(ep.observe()[-1], 0.9)


class TestExecutor(unittest.TestCase):
    def test_burn_delivers_what_was_ordered(self):
        ep = episode()
        v0 = ep.ship.norm_velocity_mps
        delivered = ep.burn(70.0, 0.0)
        self.assertAlmostEqual(delivered, 70.0, delta=1e-3)
        self.assertGreater(ep.ship.norm_velocity_mps, v0 + 69.0)  # prograde, a few seconds of gravity aside

    def test_burn_holds_its_inertial_direction_without_turning(self):
        ep = episode()
        ep.burn(300.0, 0.0)
        att = ep.ship.attitude_rad
        self.assertEqual(ep.ship.pitch_rate_radps, 0.0)
        self.assertAlmostEqual(att, math.atan2(*ep.ship.velocity_mps[::-1]), delta=0.2)

    def test_coast_to_apoapsis(self):
        ep = episode(start_alt_m=TARGET_ALT, start_other_apsis_alt_m=120.0e3)  # starts at periapsis
        self.assertAlmostEqual(true_anomaly(ep.ship, ep.planet), 0.0, delta=1e-3)
        ep.coast_to(math.pi)
        self.assertAlmostEqual(alt_km(np.linalg.norm(ep.ship.position_m)), 120.0, delta=0.1)
        a = 0.5 * ((600.0e3 + TARGET_ALT) + (600.0e3 + 120.0e3))
        half_period = math.pi * math.sqrt(a ** 3 / ep.planet.gravitational_parameter)
        self.assertAlmostEqual(ep.t, half_period, delta=1.0)  # 974 s; the coast steps 1 s

    def test_done_first_coasts_to_the_end(self):
        ep = episode()
        reward = ep.step([0.5, 0.0, 0.5])
        self.assertTrue(ep.done)
        self.assertEqual(ep.outcome, "crashed")  # the grazing start, left alone, hits the ground
        self.assertEqual(reward, CRASH_REWARD)
        self.assertEqual(ep.burns, [])

    def test_at_most_decisions_max(self):
        ep = episode()
        n = 0
        while not ep.done:
            ep.step(encode(Burn(math.pi, 1.0, 0.0)))
            n += 1
        self.assertLessEqual(n, DECISIONS_MAX)


class TestReward(unittest.TestCase):
    def test_a_periapsis_in_the_air_pays_half(self):
        low = episode(start_alt_m=75.6e3, start_other_apsis_alt_m=69.2e3)
        high = episode(start_alt_m=77.7e3, start_other_apsis_alt_m=71.9e3)
        for ep in (low, high):
            ep.finish()
        self.assertEqual(low.outcome, "decaying")
        self.assertEqual(high.outcome, "on_target")
        self.assertLess(low.reward(), 0.55 * high.reward())

    def test_delta_v_costs(self):
        a, b = episode(start_alt_m=TARGET_ALT), episode(start_alt_m=TARGET_ALT)
        b.ship.dv_spent_mps = 500.0
        self.assertAlmostEqual(a.reward() - b.reward(), 0.1, places=9)


class TestDeltaVToTargetReward(unittest.TestCase):
    """The "dv" reward (#40): the orbit is scored by the delta-v still needed to put it on target.
    C5 link 2's learned helmsman stopped at 95/75 km, where k10 pays 0.94; finishing gained it
    0.06. Here finishing must pay clearly more than the burn costs."""

    @staticmethod
    def _orbit(ra_km, rp_km, reward="dv"):
        # the fixed start begins at `start_alt_m` with the other apsis at `start_other_apsis_alt_m`
        ep = episode(start_alt_m=ra_km * 1e3, start_other_apsis_alt_m=rp_km * 1e3)
        ep.reward_mode = reward
        return ep

    def test_on_target_needs_nothing(self):
        ep = self._orbit(TARGET_ALT / 1e3, TARGET_ALT / 1e3)
        self.assertLess(dv_to_target_mps(ep.ship, ep.planet, TARGET_ALT), 0.05)

    def test_one_apsis_on_target_is_one_burn_at_it(self):
        """95/75 km: lower the apoapsis by burning at the periapsis, by vis-viva by hand."""
        ep = self._orbit(95.0, 75.0)
        mu, r_p, r_a = ep.planet.gravitational_parameter, ep.ship.r_periapsis, ep.ship.r_apoapsis
        by_hand = math.sqrt(mu * (2.0 / r_p - 2.0 / (r_p + r_a))) - math.sqrt(mu / r_p)
        self.assertAlmostEqual(dv_to_target_mps(ep.ship, ep.planet, TARGET_ALT), by_hand, delta=0.01)
        self.assertAlmostEqual(by_hand, 16.6, delta=0.1)

    def test_scores_fall_with_the_miss(self):
        rewards = [self._orbit(ra, rp).reward() for ra, rp in
                   ((75.0, 75.0), (80.0, 75.0), (95.0, 75.0), (120.0, 75.0), (300.0, 75.0))]
        self.assertEqual(rewards, sorted(rewards, reverse=True))
        self.assertGreater(rewards[0] - rewards[2], 0.4)  # k10: 0.06

    def test_finishing_pays_more_than_the_burn_costs(self):
        """At 95/75 km, one more burn of ~16.6 m/s puts the orbit on target."""
        for reward, least_gain in (("dv", 0.4), ("k10", 0.0)):
            stop = self._orbit(95.0, 75.0, reward)
            done = self._orbit(TARGET_ALT / 1e3, TARGET_ALT / 1e3, reward)
            fix = dv_to_target_mps(stop.ship, stop.planet, TARGET_ALT)
            stop.ship.dv_spent_mps, done.ship.dv_spent_mps = 150.0, 150.0 + fix
            self.assertGreater(done.reward() - stop.reward(), least_gain, reward)

    def test_a_periapsis_in_the_air_still_pays_half(self):
        low, high = self._orbit(75.6, 69.2), self._orbit(77.7, 71.9)
        for ep in (low, high):
            ep.finish()
        self.assertEqual((low.outcome, high.outcome), ("decaying", "on_target"))
        self.assertLess(low.reward(), 0.55 * high.reward())

    def test_not_bound_is_as_far_as_an_order_goes(self):
        ep = self._orbit(TARGET_ALT / 1e3, TARGET_ALT / 1e3)
        ep.ship.velocity_mps = ep.ship.velocity_mps * 1.5
        ep.ship.calculate_properties(planet=ep.planet)
        ep.ship.calculate_ra_rp(planet=ep.planet)
        self.assertEqual(dv_to_target_mps(ep.ship, ep.planet, TARGET_ALT), DV_MAX_MPS)

    def test_scripted_helmsman_scores_near_one(self):
        """Gate 0a's evaluation starts, flown by the scripted helmsman, under the dv reward."""
        for seed in range(424242, 424250):
            ep = episode(seed=seed, progress_signal=HARDEST)
            ep.reward_mode = "dv"
            fly(ep, scripted_order)
            self.assertEqual(ep.outcome, "on_target", f"seed {seed}")
            self.assertGreater(ep.reward() + 0.2e-3 * ep.ship.dv_spent_mps, 0.7, f"seed {seed}")

    def test_the_mode_is_checked_and_k10_stays_the_default(self):
        self.assertEqual(episode().reward_mode, "k10")
        env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=0,
                          start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0)
        with self.assertRaises(ValueError):
            HelmsmanEpisode.from_environment(env, reward="k100")

    def test_evaluation_records_the_distance_in_delta_v(self):
        """Recorded for every reward, so k10 and dv runs compare on one scale."""
        from ksp_sim.rl.train_helmsman import episode_summary
        on = episode_summary(fly(episode(), scripted_order), 1.0)
        self.assertEqual(on["outcome"], "on_target")
        self.assertLess(on["dv_to_target_mps"], 5.0)
        high = episode(start_alt_m=95.0e3, start_other_apsis_alt_m=TARGET_ALT)
        high.finish()
        self.assertAlmostEqual(episode_summary(high, 1.0)["dv_to_target_mps"], 16.6, delta=0.1)
        crashed = episode(start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0)
        crashed.ship.crashed = True
        self.assertIsNone(episode_summary(crashed, 1.0)["dv_to_target_mps"])

    def test_trainer_passes_the_mode_on(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, new_episode
        self.assertEqual(HelmsmanConfig().reward, "k10")
        self.assertEqual(new_episode("grazing", 0, reward="dv").reward_mode, "dv")


class TestScriptedHelmsman(unittest.TestCase):
    def test_grazing_start_in_one_burn(self):
        ep = fly(episode(), scripted_order)
        self.assertEqual(ep.outcome, "on_target")
        self.assertEqual(len(ep.burns), 1)
        self.assertTrue(60.0 < ep.ship.dv_spent_mps < 80.0)

    def test_gate_0a_evaluation_starts(self):
        """The scripted bar on Gate 0a's evaluation seeds: 8/8 on target."""
        for seed in range(424242, 424250):
            ep = fly(episode(seed=seed, progress_signal=HARDEST), scripted_order)
            self.assertEqual(ep.outcome, "on_target", f"seed {seed}")
            self.assertLessEqual(len(ep.burns), 3)


@pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
class TestTraining(unittest.TestCase):
    def test_one_epoch_trains_and_evaluates(self):
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "2", "--seed", "1"])
            import json, os
            result = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            self.assertEqual(result["hardest"]["episodes"], 8)
            self.assertEqual(result["fixed_grazing"]["episodes"], 1)
            self.assertTrue(os.path.exists(os.path.join(run_dir, "latest.weights.h5")))

    def test_evaluation_decodes_with_the_trained_encoding(self):
        """A squared-encoding policy must be judged through the squared map, not the linear one."""
        from ksp_sim.rl import train_helmsman as th
        u1 = DV_DEADZONE + (1.0 - DV_DEADZONE) * math.sqrt(20.0 / DV_MAX_MPS)

        def constant_policy(obs, training=False):  # burn 20 m/s prograde at apoapsis (squared)
            return np.array([[0.5, u1, 0.5]]), np.zeros((1, 1))
        ordered = {}
        for enc in ("linear", "squared"):
            r = th.evaluate(constant_policy, episodes=1, dv_encoding=enc)
            ordered[enc] = r["fixed_grazing"]["per_episode"][0]["burns"][0]["ordered_mps"]
        self.assertAlmostEqual(ordered["squared"], 20.0, places=1)
        self.assertAlmostEqual(ordered["linear"], 1000.0 * (u1 - DV_DEADZONE) / (1.0 - DV_DEADZONE), places=1)

    def test_evaluation_flies_the_trained_cap(self):
        """A policy trained with 10 decisions must be judged with 10, not the default 5."""
        from ksp_sim.rl import train_helmsman as th

        def policy(obs, training=False):  # never "done": 0.1 m/s prograde just ahead, every decision
            return np.array([[just_ahead(np.asarray(obs)[0]), DV_DEADZONE + 0.001, 0.5]]), np.zeros((1, 1))
        n = {cap: th.evaluate(policy, episodes=1, decisions_max=cap)["fixed_grazing"]["per_episode"][0]["decisions"]
             for cap in (5, 10)}
        self.assertEqual(n, {5: 5, 10: 10})


if __name__ == "__main__":
    unittest.main()
