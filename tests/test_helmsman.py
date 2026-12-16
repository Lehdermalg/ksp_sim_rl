"""The helmsman's executor and scripted baseline (#59, FINDINGS C5). An ordered burn is flown
exactly; the scripted helmsman must fly Gate 0a's evaluation before a learned one is trusted
(CLAUDE.md, Verification)."""

import math
import tempfile
import unittest

import numpy as np
import pytest

from ksp_sim.environment import Environment
from ksp_sim.helmsman import (ACTION_DIM, CRASH_REWARD, DECISIONS_MAX, DONE_THRESHOLD, DV_DEADZONE,
                              DV_ENCODINGS, DV_MAX_MPS, EPISODE_S, OBS_DIM, Burn, HelmsmanEpisode,
                              action_dim, decode, dv_to_target_mps, encode, fly, obs_dim, scripted_order,
                              true_anomaly)
from tests.helpers import TARGET_ALT

HARDEST = 1.0e6


def episode(seed=0, dv_encoding="linear", decisions_max=DECISIONS_MAX, done_output=False, **start):
    start = start or {"start_alt_m": TARGET_ALT, "start_other_apsis_alt_m": 0.0}
    env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=seed, **start)
    return HelmsmanEpisode.from_environment(env, dv_encoding=dv_encoding, decisions_max=decisions_max,
                                            done_output=done_output)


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
        self.assertEqual(DV_ENCODINGS, ("linear", "squared", "log"))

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


class TestDoneOutput(unittest.TestCase):
    """"Done" as its own output (C5, the "done" arm). Off, everything is as before; on, a decision
    is four numbers, u3 > DONE_THRESHOLD stops, and u1 orders delta-v over the whole of [0, 1]."""

    def test_off_by_default(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, new_episode
        self.assertFalse(HelmsmanConfig().done_output)
        self.assertFalse(new_episode("grazing", 0).done_output)
        self.assertEqual((ACTION_DIM, action_dim(), action_dim(True)), (3, 3, 4))
        self.assertTrue(new_episode("grazing", 0, done_output=True).done_output)

    def test_off_path_is_mains_arithmetic(self):
        """Off, u1 decodes exactly as before the flag (the dead zone is "done"), and a fourth
        number is ignored. ("log" came later, #110: it has no "before".)"""
        for enc in ("linear", "squared"):
            for u1 in (0.0, 0.05, DV_DEADZONE, DV_DEADZONE + 1e-12, 0.118, 0.2, 0.5, 0.99, 1.0):
                if u1 <= DV_DEADZONE:  # main's expressions, grouped as main groups them
                    want = 0.0
                elif enc == "squared":
                    want = DV_MAX_MPS * ((u1 - DV_DEADZONE) / (1.0 - DV_DEADZONE)) ** 2
                else:
                    want = DV_MAX_MPS * (u1 - DV_DEADZONE) / (1.0 - DV_DEADZONE)
                b = decode([0.3, u1, 0.6], enc)
                self.assertEqual(b.dv_mps, want, (enc, u1))
                self.assertEqual(b.done, u1 <= DV_DEADZONE, (enc, u1))
                self.assertEqual(decode([0.3, u1, 0.6, 1.0], enc), b)
                self.assertEqual(len(encode(b, enc)), 3)

    def test_on_path_u1_has_no_dead_zone(self):
        for u1, lin, sq in ((0.0, 0.0, 0.0), (0.05, 50.0, 2.5), (0.5, 500.0, 250.0), (1.0, 1000.0, 1000.0)):
            self.assertAlmostEqual(decode([0.5, u1, 0.5, 0.0], "linear", True).dv_mps, lin)
            self.assertAlmostEqual(decode([0.5, u1, 0.5, 0.0], "squared", True).dv_mps, sq)
            self.assertFalse(decode([0.5, u1, 0.5, 0.0], "squared", True).done)

    def test_on_path_u3_stops(self):
        self.assertFalse(decode([0.5, 0.5, 0.5, DONE_THRESHOLD], "squared", True).done)
        self.assertTrue(decode([0.5, 0.5, 0.5, DONE_THRESHOLD + 1e-9], "squared", True).done)
        self.assertTrue(decode([0.5, 0.9, 0.5, 0.9], "squared", True).done)  # whatever u1 orders
        self.assertEqual(DONE_THRESHOLD, 0.5)

    def test_on_path_needs_four_numbers(self):
        with self.assertRaises(ValueError):
            decode([0.5, 0.5, 0.5], "squared", True)

    def test_on_path_round_trip(self):
        for enc in DV_ENCODINGS:
            for burn in (Burn(0.0, 0.5, 0.0), Burn(math.pi, 20.0, math.pi), Burn(1.0, 450.0, -0.3),
                         Burn(2.0, 1000.0, 0.3)):
                u = encode(burn, enc, True)
                self.assertEqual(len(u), 4)
                back = decode(u, enc, True)
                self.assertAlmostEqual(back.true_anomaly_rad, burn.true_anomaly_rad, places=9)
                self.assertAlmostEqual(back.dv_mps, burn.dv_mps, places=9)
                self.assertAlmostEqual(math.remainder(back.angle_rad - burn.angle_rad, 2 * math.pi), 0.0, places=9)
                self.assertFalse(back.done)
            self.assertTrue(decode(encode(Burn(0.0, 0.0, 0.0), enc, True), enc, True).done)
            self.assertTrue(decode(encode(Burn(0.0, 50.0, 0.0, done=True), enc, True), enc, True).done)

    def test_a_stop_is_not_flown(self):
        """u3 stops before the order: the burn u1 asks for is never made."""
        ep = episode(done_output=True)
        ep.step([0.5, 0.9, 0.5, 0.9])
        self.assertTrue(ep.done)
        self.assertEqual((ep.burns, ep.ship.dv_spent_mps, ep.decisions, ep.ended_by), ([], 0.0, 1, "done"))
        off = episode()
        off.step([0.5, 0.0, 0.5])  # the off path's "done" first: the grazing start crashes
        self.assertEqual((ep.outcome, ep.t, ep.reward()), (off.outcome, off.t, off.reward()))

    def test_a_zero_order_flies_nothing_and_goes_on(self):
        ep = episode(done_output=True)
        ep.step([0.5, 0.0, 0.5, 0.0])
        self.assertFalse(ep.done)
        self.assertEqual((ep.burns, ep.t, ep.decisions), ([], 0.0, 1))

    def test_ended_by(self):
        off = episode()
        off.step([0.5, 0.0, 0.5])
        self.assertEqual(off.ended_by, "done")
        for done_output in (False, True):
            ep = episode(done_output=done_output, decisions_max=3)
            while not ep.done:
                self.assertIsNone(ep.ended_by)
                ep.step(encode(Burn(2.0 * math.pi * just_ahead(ep.observe()), 0.1, 0.0), "linear", done_output))
            self.assertEqual((ep.ended_by, ep.decisions), ("cap", 3))

    def test_the_scripted_helmsman_flies_gate_0a_the_same_with_the_flag(self):
        """Gate 0a's evaluation (424242-424249): 8/8 on target, the same delta-v and burns."""
        for enc in DV_ENCODINGS:
            on_target = 0
            for seed in range(424242, 424250):
                off = fly(episode(seed=seed, dv_encoding=enc, progress_signal=HARDEST), scripted_order)
                on = fly(episode(seed=seed, dv_encoding=enc, done_output=True, progress_signal=HARDEST),
                         scripted_order)
                self.assertEqual(on.outcome, off.outcome)
                self.assertEqual((on.decisions, len(on.burns), on.ended_by), (off.decisions, len(off.burns), "done"))
                self.assertAlmostEqual(on.ship.dv_spent_mps, off.ship.dv_spent_mps, places=6)
                on_target += on.outcome == "on_target"
            self.assertEqual(on_target, 8, enc)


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

    def test_done_output_trains_and_counts_how_episodes_end(self):
        """A four-output run trains, and metrics.csv counts how each episode ended jointly with
        its outcome, agreeing with both marginal counts."""
        import csv, json, os
        from collections import Counter
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "8", "--seed", "1",
                     "--reward", "dv", "--dv-encoding", "squared", "--decisions-max", "10", "--done-output"])
            row = next(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
            joint = json.loads(row["ended_by_outcome"])
            self.assertEqual(sum(joint.values()), 8)
            by_end, by_outcome = Counter(), Counter()
            for k, n in joint.items():
                end, outcome = k.split("/")
                by_end[end] += n
                by_outcome[outcome] += n
            self.assertEqual(dict(by_end), json.loads(row["ended_by"]))
            self.assertEqual(dict(by_outcome), json.loads(row["outcomes"]))
            self.assertTrue(json.load(open(os.path.join(run_dir, "config.json")))["done_output"])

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

    def test_evaluation_flies_the_trained_done_output(self):
        """A four-output policy must be judged with u3 as its stop, and its u1 without the dead zone."""
        from ksp_sim.rl import train_helmsman as th

        def stop_policy(obs, training=False):  # u1 alone would order a burn; u3 says stop
            return np.array([[0.5, 0.5, 0.5, 0.9]]), np.zeros((1, 1))
        e = th.evaluate(stop_policy, episodes=1, done_output=True)["fixed_grazing"]["per_episode"][0]
        self.assertEqual((e["decisions"], e["ended_by"], e["burns"]), (1, "done", []))

        def burn_policy(obs, training=False):  # 50 m/s prograde just ahead (linear, no dead zone)
            return np.array([[just_ahead(np.asarray(obs)[0]), 0.05, 0.5, 0.1]]), np.zeros((1, 1))
        e = th.evaluate(burn_policy, episodes=1, done_output=True)["fixed_grazing"]["per_episode"][0]
        self.assertAlmostEqual(e["burns"][0]["ordered_mps"], 50.0, places=1)


class TestObserveClock(unittest.TestCase):
    """The clock arm (C5): with `observe_clock` the observation ends with the share of the
    4000 s window still left. Off, the observation is exactly as before."""

    def test_off_by_default(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, new_episode
        self.assertFalse(HelmsmanConfig().observe_clock)
        ep = new_episode("grazing", 0)
        self.assertFalse(ep.observe_clock)
        self.assertEqual((OBS_DIM, obs_dim(), obs_dim(True)), (11, 11, 12))
        self.assertEqual(ep.observe().shape, (OBS_DIM,))

    def test_the_clock_is_appended_and_the_rest_unchanged(self):
        from ksp_sim.rl.train_helmsman import new_episode
        for seed in (424242, 424249):
            off = new_episode("hardest", seed)
            on = new_episode("hardest", seed, observe_clock=True)
            o_off, o_on = off.observe(), on.observe()
            self.assertEqual(o_on.shape, (OBS_DIM + 1,))
            np.testing.assert_array_equal(o_on[:OBS_DIM], o_off)
            self.assertEqual(o_on[-1], 1.0)
            # the same order flown in both: the motion is the same, and the clock tells the time
            u = np.array([0.5, DV_DEADZONE + 0.05, 0.5])
            off.step(u)
            on.step(u)
            self.assertEqual(on.t, off.t)
            self.assertGreater(on.t, 0.0)
            np.testing.assert_array_equal(on.observe()[:OBS_DIM], off.observe())
            self.assertAlmostEqual(on.observe()[-1], (EPISODE_S - on.t) / EPISODE_S, places=12)

    def test_the_clock_stays_in_zero_to_one(self):
        from ksp_sim.rl.train_helmsman import new_episode
        ep = new_episode("grazing", 0, observe_clock=True)
        ep.t = EPISODE_S + 50.0
        self.assertEqual(ep.observe()[-1], 0.0)

    def test_a_crashed_observation_has_the_clock_s_length(self):
        from ksp_sim.rl.train_helmsman import new_episode
        ep = new_episode("grazing", 0, observe_clock=True)
        ep.ship.crashed = True
        np.testing.assert_array_equal(ep.observe(), np.zeros(OBS_DIM + 1))

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_clock_trains_evaluates_and_reloads(self):
        """A twelve-input run trains, records the flag, and --evaluate-only rebuilds the
        twelve-input model from its config (the weights would not load into eleven)."""
        import json, os
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "4", "--seed", "1",
                     "--reward", "dv", "--dv-encoding", "squared", "--decisions-max", "10", "--observe-clock"])
            self.assertTrue(json.load(open(os.path.join(run_dir, "config.json")))["observe_clock"])
            first = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            th.main(["--run-dir", run_dir, "--evaluate-only"])
            again = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            self.assertEqual(again["hardest"]["per_episode"], first["hardest"]["per_episode"])

    def test_evaluation_flies_the_trained_observation(self):
        """A policy trained with the clock must be judged with it: it is shown twelve numbers."""
        from ksp_sim.rl import train_helmsman as th
        seen = set()

        def policy(obs, training=False):  # done at once; records the observation's length
            seen.add(np.asarray(obs).shape[1])
            return np.array([[0.5, 0.0, 0.5]]), np.zeros((1, 1))
        th.evaluate(policy, episodes=1, observe_clock=True)
        self.assertEqual(seen, {OBS_DIM + 1})
        seen.clear()
        th.evaluate(policy, episodes=1)
        self.assertEqual(seen, {OBS_DIM})


class TestSigmaSchedule(unittest.TestCase):
    """The plain sigma anneal (C5): with `sigma_final`, sigma falls linearly from `sigma` at
    epoch 0 to `sigma_final` at the last epoch; collect and the update use the same sigma in an
    epoch. Off, sigma is `sigma` throughout, exactly as before."""

    @staticmethod
    def policy(obs, training=False):  # numpy, no TensorFlow: a fixed order and value
        n = np.asarray(obs).shape[0]
        return np.tile([[0.5, 0.2, 0.5]], (n, 1)), np.zeros((n, 1))

    def test_off_by_default_sigma_is_constant(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, sigma_at
        c = HelmsmanConfig()
        self.assertIsNone(c.sigma_final)
        self.assertEqual({sigma_at(c, e) for e in range(c.epochs)}, {c.sigma})

    def test_endpoints_and_monotone(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, sigma_at
        c = HelmsmanConfig(sigma=0.05, sigma_final=0.01, epochs=300)
        s = [sigma_at(c, e) for e in range(c.epochs)]
        self.assertEqual((s[0], s[-1]), (0.05, 0.01))
        self.assertTrue(all(b < a for a, b in zip(s, s[1:])))
        self.assertAlmostEqual(sigma_at(c, 299 / 2), 0.03, places=15)  # linear: the midpoint
        steps = np.diff(s)
        self.assertAlmostEqual(float(steps.max() - steps.min()), 0.0, places=15)
        rising = HelmsmanConfig(sigma=0.01, sigma_final=0.05, epochs=10)
        self.assertEqual((sigma_at(rising, 0), sigma_at(rising, 9)), (0.01, 0.05))

    def test_sigma_final_must_be_positive(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig
        for bad in (0.0, -0.01):
            with self.assertRaises(ValueError):
                HelmsmanConfig(sigma_final=bad)

    def test_collect_draws_and_scores_with_the_epoch_sigma(self):
        """The epoch's actions are drawn with its sigma and their log-probabilities computed
        with it, and stats report that sigma for the update."""
        from ksp_sim.controls import gaussian_log_prob_np
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, collect, sigma_at
        c = HelmsmanConfig(sigma=0.05, sigma_final=0.01, epochs=5, episodes_per_epoch=2,
                           dv_encoding="squared", decisions_max=3)
        for epoch in (0, 2, 4):
            batch, stats = collect(self.policy, c, epoch, np.random.default_rng(0))
            self.assertEqual(stats["sigma"], sigma_at(c, epoch))
            mu = self.policy(batch["obs"])[0]
            want = gaussian_log_prob_np(mu, stats["sigma"], batch["actions"]).sum(axis=-1)
            np.testing.assert_allclose(batch["log_probs"], want, rtol=1e-5)
        # the noise itself scales with sigma: the same draws, a fifth of the spread at the end
        # (actions are stored as float32)
        mu0 = self.policy(np.zeros((1, 11)))[0][0]
        a0 = collect(self.policy, c, 0, np.random.default_rng(1))[0]["actions"][0]
        a4 = collect(self.policy, c, 4, np.random.default_rng(1))[0]["actions"][0]
        np.testing.assert_allclose(a4 - mu0, (a0 - mu0) * 0.2, atol=1e-7)

    def test_off_collect_is_the_constant_sigma(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, collect
        c = HelmsmanConfig(episodes_per_epoch=2, decisions_max=3)
        stats = collect(self.policy, c, 7, np.random.default_rng(0))[1]
        self.assertEqual(stats["sigma"], c.sigma)

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_training_updates_with_the_collected_sigma_and_logs_it(self):
        import csv, json, os
        from unittest import mock
        from ksp_sim.rl import model as rl_model
        from ksp_sim.rl import train_helmsman as th
        used = []
        real = rl_model.losses

        def spy(*args, **kwargs):
            used.append(float(args[6]))
            return real(*args, **kwargs)
        with tempfile.TemporaryDirectory() as run_dir, mock.patch.object(rl_model, "losses", spy):
            th.main(["--run-dir", run_dir, "--epochs", "3", "--episodes-per-epoch", "2", "--seed", "1",
                     "--decisions-max", "3", "--sigma-final", "0.01"])
            rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
            np.testing.assert_allclose([float(r["sigma"]) for r in rows], [0.05, 0.03, 0.01], rtol=1e-12)
            self.assertEqual(json.load(open(os.path.join(run_dir, "config.json")))["sigma_final"], 0.01)
        # every minibatch of an epoch used that epoch's sigma, and the epochs in order
        np.testing.assert_allclose(sorted(set(used), reverse=True), [0.05, 0.03, 0.01], rtol=1e-12)
        self.assertEqual(used, sorted(used, reverse=True))


def same_burns(test, a, b):
    """Two lists of (start time, ordered, delivered) burns, equal to rounding (1e-9 relative)."""
    test.assertEqual(len(a), len(b))
    for x, y in zip(a, b):
        for p, q in zip(x, y):
            test.assertAlmostEqual(float(p), float(q), delta=1e-9 * max(1.0, abs(float(p))))


class TestIntents(unittest.TestCase):
    """The named intents (#107): with `intents` a decision is the vector action's four numbers
    and six scores; the highest names the choice. "free" burns where u0 and the way (u2, u3)
    say; the four named ones burn at an apsis, along or against the velocity; "done" ends the
    episode. u1 is the delta-v over the whole of [0, 1], no dead zone. Off, everything is as
    before."""

    OPTS = dict(dv_encoding="squared", direction_encoding="vector")

    @staticmethod
    def ep(start_km, other_km, coast="kepler", episode_s=EPISODE_S):
        env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=0,
                          start_alt_m=start_km * 1e3, start_other_apsis_alt_m=other_km * 1e3)
        return HelmsmanEpisode.from_environment(env, reward="dv", dv_encoding="squared", decisions_max=10,
                                                coast=coast, direction_encoding="vector", intents=True,
                                                episode_s=episode_s)

    @classmethod
    def order(cls, intent, dv, nu=0.0, angle=0.0):
        return encode(Burn(nu, dv, angle, intent=intent), intents=True, **cls.OPTS)

    @staticmethod
    def apsides_km(ep):
        return alt_km(ep.ship.r_apoapsis), alt_km(ep.ship.r_periapsis)

    def test_action_dim_and_refusals(self):
        from ksp_sim.helmsman import INTENT_DIM, INTENTS
        self.assertEqual(INTENTS, ("free", "raise_apoapsis", "lower_apoapsis", "raise_periapsis", "lower_periapsis",
                                   "done"))
        self.assertEqual(action_dim(False, "vector", True), ACTION_DIM + 1 + INTENT_DIM)
        self.assertEqual(action_dim(False, "vector"), ACTION_DIM + 1)  # off: as before
        with self.assertRaises(ValueError):
            action_dim(False, "angle", True)       # the free burn is the vector action
        with self.assertRaises(ValueError):
            decode([0.5] * 9, intents=True, **self.OPTS)  # nine numbers, not ten
        with self.assertRaises(ValueError):
            encode(Burn(0.0, 10.0, 0.0, intent="hover"), intents=True, **self.OPTS)
        from ksp_sim.rl.train_helmsman import HelmsmanConfig
        with self.assertRaises(ValueError):
            HelmsmanConfig(intents=True)            # direction_encoding "angle"
        self.assertFalse(HelmsmanConfig().intents)

    def test_free_is_the_vector_action_with_u1_over_its_whole_range(self):
        """Where and which way are the vector action's; how much is DV_MAX_MPS u1**2 ("squared"),
        DV_MAX_MPS u1 ("linear") or (1 + DV_MAX_MPS)**u1 - 1 ("log", d0 1 m/s) with no dead zone, so every delta-v the vector action can
        order is still reachable, and a small u1 is a small burn, never "done"."""
        rng = np.random.default_rng(3)
        for enc in DV_ENCODINGS:
            for _ in range(200):
                u = rng.uniform(0.0, 1.0, 10)
                u[4] = u[5:].max() + 0.01           # "free" scores highest
                a = decode(u, enc, intents=True, direction_encoding="vector")
                b = decode(u[:4], enc, direction_encoding="vector")
                self.assertEqual(a.intent, "free")
                self.assertEqual((a.true_anomaly_rad, a.angle_rad), (b.true_anomaly_rad, b.angle_rad))
                want = ((1.0 + DV_MAX_MPS) ** u[1] - 1.0 if enc == "log"
                        else DV_MAX_MPS * (u[1] ** 2 if enc == "squared" else u[1]))
                self.assertAlmostEqual(a.dv_mps, want, places=9)
                self.assertFalse(a.done)

    def test_named_intents_fix_place_and_direction_and_keep_u1(self):
        from ksp_sim.helmsman import INTENT_BURNS, INTENTS
        rng = np.random.default_rng(4)
        for k, name in enumerate(INTENTS[1:5], start=1):
            for _ in range(50):
                u = rng.uniform(0.0, 1.0, 10)
                u[4 + k] = u[4:].max() + 0.01
                b = decode(u, intents=True, **self.OPTS)
                self.assertEqual(b.intent, name)
                self.assertEqual((b.true_anomaly_rad, b.angle_rad), INTENT_BURNS[name])
                self.assertAlmostEqual(b.dv_mps, DV_MAX_MPS * u[1] ** 2, places=9)
                self.assertFalse(b.done)

    def test_done_is_its_own_choice(self):
        """"Done" ends the episode with nothing flown whatever u1 says; any other choice with
        u1 = 0 is a burn of 0 m/s: nothing is flown and nothing ends."""
        from ksp_sim.helmsman import INTENTS
        for u1 in (0.0, 0.05, 0.5, 1.0):
            u = self.order("done", 0.0)
            u[1] = u1
            self.assertTrue(decode(u, intents=True, **self.OPTS).done)
            ep = self.ep(100, 130)
            ep.step(u)
            self.assertEqual((ep.done, ep.ended_by, ep.burns, ep.intent_log), (True, "done", [], ["done"]))
        for name in INTENTS[:5]:
            u = self.order(name, 50.0, nu=0.3 * 2 * math.pi)
            u[1] = 0.0
            b = decode(u, intents=True, **self.OPTS)
            self.assertEqual((b.intent, b.dv_mps, b.done), (name, 0.0, False))
            ep = self.ep(100, 130)
            ep.step(u)
            self.assertEqual((ep.done, ep.intent_log, [d for _, _, d in ep.burns]), (False, [name], [0.0]))
        tiny = self.order("lower_apoapsis", 0.5)  # half a metre per second is a burn, not a stop
        ep = self.ep(100, 130)
        ep.step(tiny)
        self.assertFalse(ep.done)
        self.assertAlmostEqual(ep.burns[0][2], 0.5, delta=1e-3)

    def test_zero_is_the_limit_of_a_small_burn(self):
        """0 m/s and 1e-6 m/s are flown alike: both coast to their point and deliver nothing
        there, decision after decision, so they end at the same time and the same way (the
        review of #108: 0 stayed put and ran to the cap at t 0, 0.001 m/s coasted)."""
        from ksp_sim.helmsman import INTENTS
        for name in INTENTS[:5]:
            for coast in ("kepler", "verlet"):
                ends = []
                for dv in (0.0, 1e-6):
                    ep = self.ep(100, 60, coast=coast)
                    u = self.order(name, 5.0, nu=0.3 * 2 * math.pi)
                    u[1] = math.sqrt(dv / DV_MAX_MPS)
                    ts = []
                    while not ep.done:
                        ep.step(u)
                        ts.append(ep.t)
                    ends.append((ts, ep.ended_by, ep.outcome))
                self.assertEqual(ends[0], ends[1], (name, coast))
                if name == "free":
                    self.assertGreater(ends[0][0][0], 0.0)  # it coasted, it didn't stay at t 0

    def test_round_trip_and_ties(self):
        from ksp_sim.helmsman import INTENTS
        for name in INTENTS[:5]:
            b = decode(self.order(name, 37.0, nu=1.3, angle=2.0), intents=True, **self.OPTS)
            self.assertEqual(b.intent, name)
            self.assertAlmostEqual(b.dv_mps, 37.0, places=9)
        for done in (Burn(0.0, 0.0, 0.0), Burn(1.0, 20.0, 0.0, done=True), Burn(1.0, 20.0, 0.0, intent="done")):
            self.assertEqual(decode(encode(done, intents=True, **self.OPTS), intents=True, **self.OPTS).intent, "done")
        u = np.full(10, 0.5)
        self.assertEqual(decode(u, intents=True, **self.OPTS).intent, "free")   # a tie: the first
        u[6] = u[8] = 0.6
        self.assertEqual(decode(u, intents=True, **self.OPTS).intent, "lower_apoapsis")

    def test_each_named_intent_moves_its_apsis(self):
        """From a 130 x 100 km orbit, starting at the periapsis: an apoapsis intent burns there and
        now; a periapsis intent coasts half an orbit to the apoapsis. 8 m/s moves its own apsis by
        about 10 km (not so far that the apsides swap) and the other by well under one."""
        for name, moved, sign, at_apoapsis in (("raise_apoapsis", 0, +1, False), ("lower_apoapsis", 0, -1, False),
                                               ("raise_periapsis", 1, +1, True), ("lower_periapsis", 1, -1, True)):
            ep = self.ep(100, 130)
            mu, R = ep.planet.gravitational_parameter, ep.planet.radius_m
            half = math.pi * math.sqrt((R + 115.0e3) ** 3 / mu)
            before = self.apsides_km(ep)
            self.assertEqual(ep.step(self.order(name, 8.0)), 0.0)
            after = self.apsides_km(ep)
            self.assertEqual(ep.intent_log, [name])
            self.assertAlmostEqual(ep.burns[0][0], half if at_apoapsis else 0.0, delta=2.0, msg=name)
            self.assertAlmostEqual(ep.burns[0][2], 8.0, delta=1e-3)
            self.assertGreater(sign * (after[moved] - before[moved]), 5.0, name)
            self.assertLess(abs(after[1 - moved] - before[1 - moved]), 1.0, name)

    def test_a_named_apsis_just_behind_is_here_not_an_orbit_later(self):
        from ksp_sim.helmsman import NOW_TOL_RAD
        ep = self.ep(100, 130)
        ep.coast_until(3.0)  # a few seconds past the periapsis: well inside NOW_TOL_RAD
        nu = true_anomaly(ep.ship, ep.planet)
        self.assertTrue(0.0 < nu < NOW_TOL_RAD)
        ep.step(self.order("lower_apoapsis", 20.0))
        self.assertEqual(ep.burns[0][0], 3.0)

    def test_no_apsides_burns_now(self):
        ep = self.ep(100, 100)
        self.assertLess(ep.ship.eccentricity, 1e-3)
        ep.step(self.order("raise_periapsis", 20.0))
        self.assertEqual(ep.burns[0][0], 0.0)

    def test_not_bound_burns_now(self):
        ep = self.ep(100, 130)
        ship = ep.ship
        ship.velocity_mps = np.asarray(ship.velocity_mps, dtype=float) * 1.5
        ship.calculate_properties(planet=ep.planet)
        ship.calculate_velocity_r_fi_mps(planet=ep.planet)
        ship.calculate_ra_rp(planet=ep.planet)
        self.assertGreaterEqual(ship.eccentricity, 1.0)
        ep.step(self.order("lower_periapsis", 20.0))
        self.assertEqual(ep.burns[0][0], 0.0)

    def test_an_apsis_below_the_ground_crashes_with_nothing_flown(self):
        """A 10 km apoapsis over a periapsis 590 km below the ground: the coast towards the
        periapsis meets the ground, the episode ends as a crash, and nothing is flown."""
        for coast in ("kepler", "verlet"):
            ep = self.ep(10, -590, coast=coast)
            reward = ep.step(self.order("raise_apoapsis", 50.0))
            self.assertEqual((ep.outcome, ep.ended_by, ep.burns), ("crashed", "crash", []), coast)
            self.assertEqual(reward, CRASH_REWARD)

    def test_a_named_apsis_is_reached_exactly_as_a_free_burn_ordered_there(self):
        """A named intent is the free burn at its apsis and direction, coast included. That holds
        where the coast doesn't reach the apsis: towards a periapsis at or below the ground from
        75 km, drag turns the orbit in the air and `coast_to` stops at 3-30 km altitude (its
        "passed the target" rule), as it does for any order; the burn is flown there."""
        from ksp_sim.helmsman import INTENT_BURNS
        for coast in ("kepler", "verlet"):
            for other in (0, -300, 130):
                for name, (nu, angle) in INTENT_BURNS.items():
                    named, free = self.ep(75, other, coast=coast), self.ep(75, other, coast=coast)
                    named.step(self.order(name, 20.0))
                    free.step(self.order("free", 20.0, nu=nu, angle=angle))
                    key = (coast, other, name)
                    self.assertEqual(named.burns, free.burns, key)
                    self.assertEqual((named.t, named.outcome, named.ended_by), (free.t, free.outcome, free.ended_by), key)

    def test_an_apsis_after_the_window_ends_on_the_clock_with_nothing_flown(self):
        ep = self.ep(100, 130, episode_s=300.0)  # the apoapsis is ~1000 s away
        ep.step(self.order("raise_periapsis", 30.0))
        self.assertEqual((ep.ended_by, ep.burns), ("clock", []))

    def test_off_the_log_stays_empty_and_decode_is_unchanged(self):
        e = episode()
        self.assertFalse(e.intents)
        e.step(encode(Burn(math.pi, 5.0, 0.0)))
        self.assertEqual(e.intent_log, [])
        u = [0.3, 0.6, 0.2, 0.7]
        self.assertEqual(decode(u, **self.OPTS), decode(u, intents=False, **self.OPTS))
        self.assertEqual(decode(u, **self.OPTS).intent, "free")

    def test_scripted_helmsman_flies_through_named_intents_alone(self):
        """Scripted first: through the intents the scripted helmsman flies Gate 0a 8/8, on both
        coasts, the same burns as through the vector action (the orders agree to rounding: u1
        no longer passes through the dead zone), names every burn and ends on "done": it never
        needs the free burn on these starts."""
        from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode
        for coast in ("kepler", "verlet"):
            for k in range(8):
                eps = [fly(new_episode("hardest", EVAL_SEED + k, reward="dv", dv_encoding="squared",
                                       decisions_max=10, coast=coast, direction_encoding="vector", intents=i),
                           scripted_order) for i in (False, True)]
                self.assertEqual([e.outcome for e in eps], ["on_target"] * 2, (coast, k))
                same_burns(self, eps[0].burns, eps[1].burns)
                self.assertNotIn("free", eps[1].intent_log)
                self.assertEqual(eps[1].intent_log[-1], "done")

    def test_collect_counts_the_intents(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, collect
        lower = encode(Burn(0.0, 20.0, 0.0, intent="lower_apoapsis"), intents=True, **self.OPTS)

        def policy(obs, training=False):  # numpy: lower the apoapsis by 20 m/s, every decision
            n = np.asarray(obs).shape[0]
            return np.tile(lower, (n, 1)), np.zeros((n, 1))
        c = HelmsmanConfig(episodes_per_epoch=2, decisions_max=3, coast="kepler", sigma=1e-6, intents=True,
                           **self.OPTS)
        batch, stats = collect(policy, c, 0, np.random.default_rng(0))
        self.assertEqual(batch["actions"].shape[1], 10)
        self.assertEqual(set(stats["intents"]), {"lower_apoapsis"})
        self.assertEqual(sum(stats["intents"].values()), len(batch["actions"]))
        self.assertEqual(stats["intent_ties"], 0)

        def tied(obs, training=False):  # two scores far past 1: every clipped sample ties
            n = np.asarray(obs).shape[0]
            u = lower.copy()
            u[4:] = [0.0, 0.0, 3.0, 3.0, 0.0, 0.0]
            return np.tile(u, (n, 1)), np.zeros((n, 1))
        stats = collect(tied, c, 0, np.random.default_rng(0))[1]
        self.assertEqual(stats["intent_ties"], sum(stats["intents"].values()))
        self.assertEqual(set(stats["intents"]), {"lower_apoapsis"})   # the first of the tied pair

        def policy4(obs, training=False):
            n = np.asarray(obs).shape[0]
            return np.tile([[0.5, 0.2, 0.5, 0.5]], (n, 1)), np.zeros((n, 1))
        off = HelmsmanConfig(episodes_per_epoch=2, decisions_max=3, coast="kepler", **self.OPTS)
        self.assertNotIn("intents", collect(policy4, off, 0, np.random.default_rng(0))[1])

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_intents_train_evaluate_and_reload(self):
        """A ten-output run trains, logs the choices per epoch (all starts, and those that need
        lowering), records each evaluated episode's choices, and --evaluate-only rebuilds the
        ten-output model from its config."""
        import csv, json, os
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "4", "--seed", "1",
                     "--reward", "dv", "--dv-encoding", "squared", "--decisions-max", "3", "--coast", "kepler",
                     "--direction-encoding", "vector", "--intents"])
            self.assertTrue(json.load(open(os.path.join(run_dir, "config.json")))["intents"])
            rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
            self.assertGreater(sum(json.loads(rows[0]["intents"]).values()), 0)
            self.assertIn("intents_lowering", rows[0])
            self.assertEqual(int(rows[0]["intent_ties"]), 0)
            first = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            self.assertIn("intents", first["hardest"]["per_episode"][0])
            th.main(["--run-dir", run_dir, "--evaluate-only"])
            again = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            self.assertEqual(first["hardest"]["per_episode"], again["hardest"]["per_episode"])

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_off_metrics_have_the_old_columns(self):
        import csv, os
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "2", "--seed", "1",
                     "--decisions-max", "2"])
            self.assertEqual(next(csv.reader(open(os.path.join(run_dir, "metrics.csv")))), th.METRIC_FIELDS)


class TestLogEncoding(unittest.TestCase):
    """#110: the "log" delta-v scale, d0 ((1 + DV_MAX_MPS / d0)**x - 1) with d0 = 1 m/s, on every
    path. Opt-in; "linear" and "squared" are untouched (`test_off_path_is_mains_arithmetic`)."""

    PATHS = (dict(), dict(done_output=True), dict(direction_encoding="vector"),
             dict(direction_encoding="vector", intents=True))

    def test_the_ends_are_exact(self):
        from ksp_sim.helmsman import DV_LOG_D0_MPS
        self.assertEqual(DV_LOG_D0_MPS, 1.0)
        for kw in ({"done_output": True}, {"direction_encoding": "vector", "intents": True}):
            n = action_dim(**kw)
            u = np.full(n, 0.5)
            if kw.get("intents"):
                u[4:] = [0.9, 0.1, 0.1, 0.1, 0.1, 0.1]  # free
            else:
                u[3] = 0.0                               # not done
            for u1, want in ((0.0, 0.0), (1.0, DV_MAX_MPS)):
                u[1] = u1
                self.assertEqual(decode(u, "log", **kw).dv_mps, want)
        # behind the dead zone: just above it is just above 0, the top is DV_MAX_MPS
        self.assertTrue(decode([0.2, DV_DEADZONE, 0.5], "log").done)
        self.assertLess(decode([0.2, DV_DEADZONE + 1e-9, 0.5], "log").dv_mps, 1e-7)
        self.assertEqual(decode([0.2, 1.0, 0.5], "log").dv_mps, DV_MAX_MPS)

    def test_round_trip_on_every_path(self):
        for kw in self.PATHS:
            for dv in (0.01, 0.5, 1.0, 5.0, 20.0, 100.0, 400.0, 1000.0):
                burn = Burn(1.0, dv, 0.4, intent="raise_periapsis" if kw.get("intents") else "free")
                back = decode(encode(burn, "log", **kw), "log", **kw)
                self.assertAlmostEqual(back.dv_mps / dv, 1.0, places=9, msg=(kw, dv))
                self.assertFalse(back.done)

    def test_a_step_in_u1_is_the_same_ratio_everywhere(self):
        """The point of the scale: sigma on u1 moves dv + d0 by the same factor at any size."""
        for u1 in (0.05, 0.2, 0.5, 0.8, 0.95):
            lo = decode([0.2, u1, 0.5, 0.5, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1], "log",
                        direction_encoding="vector", intents=True).dv_mps
            hi = decode([0.2, u1 + 0.05, 0.5, 0.5, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1], "log",
                        direction_encoding="vector", intents=True).dv_mps
            self.assertAlmostEqual((hi + 1.0) / (lo + 1.0), 1001.0 ** 0.05, places=9)

    def test_the_scripted_helmsman_flies_gate_0a_through_the_choices(self):
        from ksp_sim.rl.train_helmsman import new_episode
        on = 0
        for seed in range(424242, 424250):
            ep = new_episode("hardest", seed, reward="dv", dv_encoding="log", decisions_max=10, coast="kepler",
                             direction_encoding="vector", intents=True)
            while not ep.done:
                ep.step(scripted_order(ep))
            on += ep.outcome == "on_target"
        self.assertEqual(on, 8)

    def test_the_trainer_takes_it(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig
        self.assertEqual(HelmsmanConfig(dv_encoding="log").dv_encoding, "log")
        self.assertEqual(HelmsmanConfig().dv_encoding, "linear")


if __name__ == "__main__":
    unittest.main()


class TestDirectionVector(unittest.TestCase):
    """The direction arm (#99, C5 link 11): with `direction_encoding="vector"` the burn's direction
    is the angle of (u2 - 0.5, u3 - 0.5). Off ("angle"), everything is as before."""

    def test_round_trip_every_direction_both_dv_encodings(self):
        for enc in DV_ENCODINGS:
            for deg in range(-180, 180, 15):
                burn = Burn(1.3, 37.0, math.radians(deg))
                u = encode(burn, enc, direction_encoding="vector")
                self.assertEqual(len(u), ACTION_DIM + 1)
                self.assertTrue(np.all((u[2:] >= 0.1 - 1e-12) & (u[2:] <= 0.9 + 1e-12)))  # never at an end
                back = decode(u, enc, direction_encoding="vector")
                self.assertAlmostEqual(back.true_anomaly_rad, burn.true_anomaly_rad, places=12)
                self.assertAlmostEqual(back.dv_mps, burn.dv_mps, places=9)
                d = (back.angle_rad - burn.angle_rad + math.pi) % (2 * math.pi) - math.pi
                self.assertAlmostEqual(d, 0.0, places=12)
                self.assertFalse(back.done)

    def test_done_and_dv_are_u1s_as_before(self):
        for enc in DV_ENCODINGS:
            self.assertTrue(decode(encode(Burn(0.0, 0.0, math.pi), enc, direction_encoding="vector"), enc,
                                   direction_encoding="vector").done)
            for u1 in (0.05, DV_DEADZONE, 0.3, 0.7, 1.0):
                a = decode([0.2, u1, 0.9], enc)
                b = decode([0.2, u1, 0.9, 0.1], enc, direction_encoding="vector")
                self.assertEqual((a.true_anomaly_rad, a.dv_mps, a.done), (b.true_anomaly_rad, b.dv_mps, b.done))

    def test_axes(self):
        v = lambda u2, u3: decode([0.0, 0.5, u2, u3], "squared", direction_encoding="vector").angle_rad
        self.assertAlmostEqual(v(0.9, 0.5), 0.0)                 # prograde
        self.assertAlmostEqual(abs(v(0.1, 0.5)), math.pi)        # retrograde, not at a sigmoid's end
        self.assertAlmostEqual(v(0.5, 0.9), math.pi / 2)         # radially out, as `burn_direction`'s + side
        self.assertAlmostEqual(v(0.5, 0.1), -math.pi / 2)        # radially in
        self.assertEqual(v(0.5, 0.5), 0.0)                       # the centre: prograde

    def test_retrograde_is_as_reachable_as_prograde_near_the_untrained_output(self):
        """The reason for the arm: outputs at 0.5 with sigma 0.05 sample retrograde (|angle| > 90
        degrees) about half the time with "vector", essentially never with "angle" (5 sigma). The
        untrained head's outputs lie at 0.49-0.51; 0.01 towards prograde gives about 0.42, 0.02
        about 0.34 (the review of #100)."""
        rng = np.random.default_rng(0)
        u = np.clip(0.5 + 0.05 * rng.standard_normal((20000, 4)), 0.0, 1.0)
        vec = np.array([abs(decode(x, "squared", direction_encoding="vector").angle_rad) > math.pi / 2 for x in u])
        ang = np.array([abs(decode(x[:3], "squared").angle_rad) > math.pi / 2 for x in u])
        self.assertGreater(vec.mean(), 0.45)
        self.assertLess(vec.mean(), 0.55)
        self.assertEqual(ang.sum(), 0)

    def test_action_dim_and_refusals(self):
        self.assertEqual(action_dim(direction_encoding="vector"), ACTION_DIM + 1)
        self.assertEqual(action_dim(False, "angle"), ACTION_DIM)
        with self.assertRaises(ValueError):
            action_dim(True, "vector")              # done_output's stop is u3 too
        with self.assertRaises(ValueError):
            decode([0.5, 0.5, 0.5, 0.5], direction_encoding="vectr")
        with self.assertRaises(ValueError):
            decode([0.5, 0.5, 0.5], direction_encoding="vector")  # three numbers
        with self.assertRaises(ValueError):
            HelmsmanEpisode.from_environment(
                Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=0,
                            start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0),
                done_output=True, direction_encoding="vector")

    def test_angle_default_is_unchanged(self):
        """Off, `encode`/`decode` are exactly the three-number functions they were."""
        for enc in DV_ENCODINGS:
            burn = Burn(2.0, 120.0, -2.5)
            self.assertTrue(np.array_equal(encode(burn, enc), encode(burn, enc, direction_encoding="angle")))
            u = [0.3, 0.6, 0.2]
            self.assertEqual(decode(u, enc), decode(u, enc, direction_encoding="angle"))

    def test_scripted_helmsman_flies_through_the_vector_encoding(self):
        """The scripted orders stay expressible: start 424249 (C5 link 11) flown on target through
        `encode`/`decode` with "vector", the same two burns as with "angle"."""
        from ksp_sim.rl.train_helmsman import new_episode
        flown = {}
        for d in ("angle", "vector"):
            ep = new_episode("hardest", 424249, reward="dv", dv_encoding="squared", decisions_max=10,
                             coast="kepler", direction_encoding=d)
            fly(ep, scripted_order)
            flown[d] = ep
            self.assertEqual(ep.outcome, "on_target")
        a, v = flown["angle"], flown["vector"]
        self.assertEqual(len(a.burns), len(v.burns))
        for (t1, o1, d1), (t2, o2, d2) in zip(a.burns, v.burns):
            self.assertAlmostEqual(t1, t2, places=6)
            self.assertAlmostEqual(o1, o2, places=6)
        self.assertAlmostEqual(a.ship.r_apoapsis, v.ship.r_apoapsis, delta=1.0)
        self.assertAlmostEqual(a.ship.r_periapsis, v.ship.r_periapsis, delta=1.0)

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_vector_trains_evaluates_and_reloads(self):
        """A four-output run trains, records the encoding, and --evaluate-only rebuilds the
        four-output model from its config."""
        import json, os
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "4", "--seed", "1",
                     "--reward", "dv", "--dv-encoding", "squared", "--decisions-max", "10",
                     "--direction-encoding", "vector"])
            self.assertEqual(json.load(open(os.path.join(run_dir, "config.json")))["direction_encoding"], "vector")
            first = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            th.main(["--run-dir", run_dir, "--evaluate-only"])
            again = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            self.assertEqual(first["hardest"]["per_episode"], again["hardest"]["per_episode"])


class TestOversampleClass(unittest.TestCase):
    """Oversampling the starts that need lowering (#102): a share of each epoch's starts comes
    from the hardest distribution restricted to `needs_lowering` (apoapsis > 80 km, semi-major
    axis >= 70 km altitude), drawn by rejection from a seed range of its own. Off (share 0),
    every epoch's seeds are exactly as before."""

    @staticmethod
    def policy(obs, training=False):  # numpy, no TensorFlow
        n = np.asarray(obs).shape[0]
        return np.tile([[0.5, 0.2, 0.5]], (n, 1)), np.zeros((n, 1))

    def test_off_by_default_the_seeds_are_unchanged(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig, epoch_seeds
        c = HelmsmanConfig(env_seed=300000)
        self.assertEqual(c.oversample_class, 0.0)
        for epoch in (0, 7, 299):
            self.assertEqual(epoch_seeds(c, epoch), [300000 + 1000 * epoch + k for k in range(64)])

    def test_a_share_replaces_the_last_episodes_with_class_starts(self):
        from ksp_sim.rl.train_helmsman import (OVERSAMPLE_FROM, OVERSAMPLE_STRIDE, HelmsmanConfig,
                                               class_episodes, epoch_seeds, needs_lowering, start_apsides_km)
        c = HelmsmanConfig(env_seed=400000, oversample_class=0.25)
        self.assertEqual(class_episodes(c), 16)
        for epoch in (0, 24, 299):
            seeds = epoch_seeds(c, epoch)
            self.assertEqual(len(seeds), 64)
            self.assertEqual(seeds[:48], [400000 + 1000 * epoch + k for k in range(48)])
            drawn = seeds[48:]
            base = OVERSAMPLE_FROM + 1000 * 400000 + OVERSAMPLE_STRIDE * epoch
            self.assertEqual(len(set(drawn)), 16)
            self.assertTrue(all(base <= x < base + OVERSAMPLE_STRIDE for x in drawn))
            # rejection: the first 16 class starts of the range, every seed skipped below the cut
            self.assertTrue(all(needs_lowering(*start_apsides_km(x)) for x in drawn))
            self.assertEqual(drawn, sorted(drawn))
            skipped = set(range(base, drawn[-1] + 1)) - set(drawn)
            self.assertFalse(any(needs_lowering(*start_apsides_km(x)) for x in skipped))
            self.assertEqual(epoch_seeds(c, epoch), seeds)  # deterministic

    def test_the_class_ranges_are_disjoint_from_every_other_stream(self):
        """For C5's env seeds (1-8 x 100000) and 300 epochs: the oversampling ranges lie above
        training's ordinary seeds, Gate 0a's and the class evaluation's, and don't overlap
        across runs or epochs."""
        from ksp_sim.rl.train_helmsman import EVAL_SEED, OVERSAMPLE_FROM, OVERSAMPLE_STRIDE
        ranges = sorted((OVERSAMPLE_FROM + 1000 * e + OVERSAMPLE_STRIDE * ep,
                         OVERSAMPLE_FROM + 1000 * e + OVERSAMPLE_STRIDE * (ep + 1))
                        for e in range(100000, 900000, 100000) for ep in range(300))
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])))
        lowest = ranges[0][0]
        self.assertGreater(lowest, 8 * 100000 + 1000 * 299 + 63)   # training's ordinary seeds
        self.assertGreater(lowest, EVAL_SEED + 7)                   # Gate 0a
        self.assertGreater(lowest, 2_001_440)                       # the class evaluation (#100)

    def test_needs_lowering(self):
        from ksp_sim.rl.train_helmsman import needs_lowering
        self.assertTrue(needs_lowering(118.4, 64.6))    # start 424249
        self.assertTrue(needs_lowering(85.0, 72.0))     # apoapsis above the band, in orbit
        self.assertTrue(needs_lowering(96.3, 67.7))     # near-orbital: falls through the band too fast
        self.assertFalse(needs_lowering(80.0, 72.0))    # apoapsis in the band
        self.assertFalse(needs_lowering(80.5, -24.6))   # suborbital: fall, then raise
        self.assertFalse(needs_lowering(96.0, 43.0))    # semi-major axis 69.5 km
        self.assertTrue(needs_lowering(96.0, 44.0))     # 70.0 km
        # every start of the apoapsis >= 105 km class evaluation (#100) needs lowering
        import importlib.util, os
        from ksp_sim.rl.train_helmsman import start_apsides_km
        path = os.path.join(os.path.dirname(__file__), os.pardir, "tools", "evaluate_class.py")
        spec = importlib.util.spec_from_file_location("evaluate_class", path)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        self.assertTrue(all(needs_lowering(*start_apsides_km(x)) for x in tool.CLASS_SEEDS))

    def test_refusals(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig
        for bad in (-0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                HelmsmanConfig(oversample_class=bad)
        with self.assertRaises(ValueError):
            HelmsmanConfig(oversample_class=0.25, start="grazing")
        with self.assertRaises(ValueError):          # rounds to no class episode
            HelmsmanConfig(oversample_class=0.005, episodes_per_epoch=64)

    def test_an_epoch_never_draws_past_its_own_range(self):
        """The probes stop at OVERSAMPLE_STRIDE: an epoch short of class starts raises rather
        than reading into the next epoch's range."""
        from unittest import mock
        from ksp_sim.rl import train_helmsman as th
        c = th.HelmsmanConfig(env_seed=100000, oversample_class=0.25)
        probed = []

        def never(apo, pe):
            return False
        real = th.start_apsides_km

        def spy(seed):
            probed.append(seed)
            return real(seed) if len(probed) < 3 else (0.0, 0.0)
        with mock.patch.object(th, "needs_lowering", never), mock.patch.object(th, "start_apsides_km", spy):
            with self.assertRaises(RuntimeError):
                th.epoch_seeds(c, 5)
        base = th.OVERSAMPLE_FROM + 1000 * 100000 + th.OVERSAMPLE_STRIDE * 5
        self.assertEqual(probed, list(range(base, base + th.OVERSAMPLE_STRIDE)))

    def test_collect_flies_the_drawn_starts(self):
        from unittest import mock
        from ksp_sim.rl import train_helmsman as th
        c = th.HelmsmanConfig(env_seed=200000, episodes_per_epoch=4, oversample_class=0.5, decisions_max=3)
        flown, real = [], th.new_episode

        def spy(start, seed, **kw):
            if "reward" in kw:                       # collect's episodes, not the class probes
                flown.append(seed)
            return real(start, seed, **kw)
        with mock.patch.object(th, "new_episode", spy):
            stats = th.collect(self.policy, c, 3, np.random.default_rng(0))[1]
        self.assertEqual(flown, th.epoch_seeds(c, 3))
        self.assertEqual(flown[:2], [203000, 203001])
        self.assertEqual(sum(stats["outcomes"].values()), 4)

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_oversampled_training_runs_and_records_the_share(self):
        import json, os
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "4", "--seed", "1",
                     "--reward", "dv", "--dv-encoding", "squared", "--decisions-max", "3",
                     "--direction-encoding", "vector", "--oversample-class", "0.25"])
            self.assertEqual(json.load(open(os.path.join(run_dir, "config.json")))["oversample_class"], 0.25)
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "eval-helmsman.json")))


class TestShaping(unittest.TestCase):
    """#111: potential-based shaping. Each decision earns discount * phi(after) - phi(before),
    phi the state's score (`reward`), phi(after) the terminal reward at the end. Off ("none"),
    the rewards are exactly as before."""

    OPTS = dict(reward="dv", dv_encoding="squared", decisions_max=10, coast="kepler", direction_encoding="vector",
                intents=True)

    def ep(self, seed, **kw):
        from ksp_sim.rl.train_helmsman import new_episode
        return new_episode("hardest", seed, **{**self.OPTS, **kw})

    def stop(self):
        return encode(Burn(0.0, 0.0, 0.0, done=True, intent="done"), "squared", direction_encoding="vector",
                      intents=True)

    def flights(self):
        """Gate 0a's starts under the scripted helmsman, and 16 random policies (crashes, the clock
        and the cap among them), as action lists per seed."""
        rng = np.random.default_rng(7)
        for seed in range(424242, 424250):
            yield seed, None
        for k in range(16):
            yield 424242 + k % 8, rng.uniform(0.0, 1.0, (10, 10))

    def fly(self, seed, actions, **kw):
        ep = self.ep(seed, **kw)
        phi0, rewards, i = ep.reward(), [], 0
        while not ep.done:
            rewards.append(ep.step(scripted_order(ep) if actions is None else actions[i]))
            i += 1
        return ep, phi0, rewards

    def test_off_is_the_terminal_reward_alone(self):
        for seed, actions in self.flights():
            ep, _, rewards = self.fly(seed, actions)
            self.assertEqual(rewards[:-1], [0.0] * (len(rewards) - 1))
            self.assertEqual(rewards[-1], ep.terminal_reward)

    def test_the_discounted_sum_telescopes(self):
        """sum gamma**i r_i = gamma**n R - phi(start) = gamma * (the unshaped discounted return) - phi(start)."""
        ends = set()
        for seed, actions in self.flights():
            ep, phi0, rewards = self.fly(seed, actions, shaping="potential", discount=0.99)
            off, _, plain = self.fly(seed, actions)
            self.assertEqual((ep.outcome, ep.ended_by, ep.burns), (off.outcome, off.ended_by, off.burns))  # same flight
            n = len(rewards)
            got = sum(0.99 ** i * r for i, r in enumerate(rewards))
            self.assertAlmostEqual(got, 0.99 ** n * ep.terminal_reward - phi0, places=12)
            unshaped = sum(0.99 ** i * r for i, r in enumerate(plain))
            self.assertAlmostEqual(got, 0.99 * unshaped - phi0, places=12)
            ends.add(ep.ended_by)
        self.assertTrue({"done", "crash"} <= ends, ends)

    def test_at_discount_1_the_plain_sum_is_the_terminal_reward_less_the_start(self):
        for seed, actions in self.flights():
            ep, phi0, rewards = self.fly(seed, actions, shaping="potential", discount=1.0)
            self.assertAlmostEqual(sum(rewards), ep.terminal_reward - phi0, places=12)

    def test_a_burn_earns_its_change_in_score(self):
        """The scripted helmsman's first order from 424242 earns 0.99 * phi(after) - phi(before), phi read
        after the burn: what a stop right after it would have been scored before any coast."""
        ep = self.ep(424242, shaping="potential")
        phi0 = ep.reward()
        r = ep.step(scripted_order(ep))
        self.assertFalse(ep.done)
        self.assertAlmostEqual(r, 0.99 * ep.reward() - phi0, places=12)
        self.assertGreater(r, 0.0)

    def test_done_earns_gamma_minus_one_phi_on_a_stable_orbit(self):
        """No terminal coast on a stable orbit: the stop earns (0.99 - 1) phi, about -0.01 phi."""
        ep = self.ep(424242, shaping="potential")
        while True:
            order = scripted_order(ep)
            if decode(order, "squared", direction_encoding="vector", intents=True).done:
                break
            ep.step(order)
        self.assertEqual(ep.outcome, "on_target")
        phi = ep.reward()
        r = ep.step(self.stop())
        self.assertEqual(ep.terminal_reward, phi)
        self.assertAlmostEqual(r, (0.99 - 1.0) * phi, places=12)

    def test_done_on_a_decaying_orbit_carries_the_coast(self):
        """424249 starts decaying (118 x 65 km): a stop coasts it to 4000 s, and the reward is
        0.99 * (the reward after the coast) - phi(start)."""
        ep = self.ep(424249, shaping="potential")
        phi0 = ep.reward()
        self.assertEqual(ep.outcome, "decaying")
        r = ep.step(self.stop())
        self.assertNotEqual(ep.terminal_reward, phi0)
        self.assertAlmostEqual(r, 0.99 * ep.terminal_reward - phi0, places=12)

    def test_unknown_shaping_and_discount_are_refused(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig
        with self.assertRaises(ValueError):
            self.ep(424242, shaping="lagrangian")
        with self.assertRaises(ValueError):
            self.ep(424242, shaping="potential", discount=0.0)
        with self.assertRaises(ValueError):
            HelmsmanConfig(shaping="lagrangian")
        self.assertEqual(HelmsmanConfig().shaping, "none")

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_training_logs_the_unshaped_reward_only_when_on(self):
        import csv, os
        from ksp_sim.rl import train_helmsman as th
        base = ["--epochs", "1", "--episodes-per-epoch", "4", "--seed", "1", "--reward", "dv", "--dv-encoding",
                "squared", "--decisions-max", "10", "--coast", "kepler", "--direction-encoding", "vector",
                "--intents"]
        with tempfile.TemporaryDirectory() as off, tempfile.TemporaryDirectory() as on:
            th.main(["--run-dir", off] + base)
            th.main(["--run-dir", on] + base + ["--shaping", "potential"])
            head_off = next(csv.reader(open(os.path.join(off, "metrics.csv"))))
            row_on = next(csv.DictReader(open(os.path.join(on, "metrics.csv"))))
            self.assertNotIn("mean_terminal_reward", head_off)
            self.assertLessEqual(-1.0, float(row_on["mean_terminal_reward"]))
            self.assertLessEqual(float(row_on["mean_terminal_reward"]), 1.0)


class TestLogWithShaping(unittest.TestCase):
    """#114: the log scale (#110) and potential shaping (#111) together, as arm C flies them. Each
    is tested alone above; here, that shaping still telescopes and leaves the flight alone when the
    orders are read on the log scale."""

    def shaping(self):
        t = TestShaping()
        t.OPTS = {**TestShaping.OPTS, "dv_encoding": "log"}
        return t

    def test_the_discounted_sum_telescopes_under_log(self):
        t, ends = self.shaping(), set()
        for seed, actions in t.flights():
            ep, phi0, rewards = t.fly(seed, actions, shaping="potential", discount=0.99)
            off, _, plain = t.fly(seed, actions)
            self.assertEqual(ep.dv_encoding, "log")
            self.assertEqual((ep.outcome, ep.ended_by, ep.burns), (off.outcome, off.ended_by, off.burns))
            got = sum(0.99 ** i * r for i, r in enumerate(rewards))
            self.assertAlmostEqual(got, 0.99 ** len(rewards) * ep.terminal_reward - phi0, places=12)
            self.assertAlmostEqual(got, 0.99 * sum(0.99 ** i * r for i, r in enumerate(plain)) - phi0, places=12)
            ends.add(ep.ended_by)
        self.assertTrue({"done", "crash"} <= ends, ends)

    def test_scripted_gate_0a_on_target_with_both(self):
        t = self.shaping()
        for seed in range(424242, 424250):
            ep, _, _ = t.fly(seed, None, shaping="potential")
            self.assertEqual(ep.outcome, "on_target", seed)

    def test_the_trainer_takes_both(self):
        from ksp_sim.rl.train_helmsman import HelmsmanConfig
        c = HelmsmanConfig(dv_encoding="log", shaping="potential", intents=True, direction_encoding="vector")
        self.assertEqual((c.dv_encoding, c.shaping, c.intents), ("log", "potential", True))
