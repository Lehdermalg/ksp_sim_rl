"""`--init-weights` (#131): training the pilot from another run's weights, actor and critic."""

import csv
import hashlib
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import pytest

from ksp_sim.pilot import PILOT_ACTION_DIM, PILOT_OBS_DIM
from ksp_sim.rl.train_pilot import PilotConfig

TINY = ["--scripted-share", "1.0", "--epochs", "1", "--episodes-per-epoch", "1", "--hidden", "16",
        "--throttle-map", "off-half", "--no-eval"]
QUIET = dict(log=lambda *a: None)


def _weights(path, hidden=16, layers=2, obs=PILOT_OBS_DIM, act=PILOT_ACTION_DIM):
    from ksp_sim.rl import model as rl_model
    model = rl_model.build_model(obs_dim=obs, hidden=hidden, layers=layers, action_dim=act)
    model.load_weights(path)
    return model.get_weights()


def _save_net(path, hidden=16, layers=2, obs=PILOT_OBS_DIM, act=PILOT_ACTION_DIM):
    from ksp_sim.rl import model as rl_model
    rl_model.build_model(obs_dim=obs, hidden=hidden, layers=layers, action_dim=act).save_weights(path)


def _rows(run_dir):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in csv.DictReader(open(os.path.join(run_dir, "metrics.csv")))]


@pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
class TestInitWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ksp_sim.rl.train_pilot import main
        cls.tmp = tempfile.mkdtemp()
        cls.source = os.path.join(cls.tmp, "source")
        main(["--run-dir", cls.source, "--seed", "5"] + TINY)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_both_heads_are_loaded_and_the_source_is_recorded(self):
        """The weights the run starts from (cp-init) are the source's, every array: trunk, policy head
        and value head. A fresh run with this seed would start elsewhere. meta.json names the file
        and its sha256."""
        from ksp_sim.rl.train_pilot import main
        d = os.path.join(self.tmp, "warm")
        main(["--run-dir", d, "--seed", "1", "--init-weights", self.source] + TINY)
        src = _weights(os.path.join(self.source, "latest.weights.h5"))
        init = _weights(os.path.join(d, "checkpoints", "cp-init.weights.h5"))
        self.assertEqual(len(init), 8)  # 2 trunk layers, then policy kernel and bias, value kernel and bias
        for a, b in zip(src, init):
            np.testing.assert_array_equal(a, b)
        fresh = os.path.join(self.tmp, "fresh")
        main(["--run-dir", fresh, "--seed", "1"] + TINY)
        self.assertFalse(os.path.exists(os.path.join(fresh, "checkpoints", "cp-init.weights.h5")))
        self.assertNotIn("init_weights", json.load(open(os.path.join(fresh, "meta.json"))))
        meta = json.load(open(os.path.join(d, "meta.json")))["init_weights"]
        h5 = os.path.join(self.source, "latest.weights.h5")
        self.assertEqual(meta["path"], os.path.abspath(h5))
        self.assertEqual(meta["sha256"], hashlib.sha256(open(h5, "rb").read()).hexdigest())
        self.assertEqual(meta["config"], os.path.abspath(os.path.join(self.source, "config.json")))
        self.assertEqual(open(os.path.join(d, "config.json")).read(), open(os.path.join(fresh, "config.json")).read())

    def test_the_initialisation_is_the_only_change(self):
        """Started from the very weights a fresh run of the same seed builds, the run is that fresh
        run: the same metrics and the same final weights. Loading consumes no random stream."""
        import tensorflow as tf

        from ksp_sim.rl.train_pilot import train
        config = PilotConfig(scripted_share=1.0, epochs=2, episodes_per_epoch=2, hidden=16, seed=3,
                             throttle_map="off-half", scheme="twin")
        own = os.path.join(self.tmp, "own.weights.h5")
        tf.keras.utils.set_random_seed(config.seed)
        _save_net(own)
        a, b = os.path.join(self.tmp, "plain3"), os.path.join(self.tmp, "own3")
        train(config, a, **QUIET)
        train(config, b, init_weights=own, **QUIET)
        self.assertEqual(_rows(a), _rows(b))
        for x, y in zip(_weights(os.path.join(a, "latest.weights.h5")), _weights(os.path.join(b, "latest.weights.h5"))):
            np.testing.assert_array_equal(x, y)

    def test_a_checkpoint_finds_its_run(self):
        from ksp_sim.rl.train_pilot import init_source
        h5, cfg = init_source(os.path.join(self.source, "checkpoints", "cp-0000.weights.h5"))
        self.assertEqual(cfg, os.path.join(self.source, "config.json"))
        h5, cfg = init_source(self.source)
        self.assertEqual(h5, os.path.join(self.source, "latest.weights.h5"))

    def test_another_network_is_refused_before_anything_is_written(self):
        from ksp_sim.rl.train_pilot import train
        bare = os.path.join(self.tmp, "bare")
        os.makedirs(bare, exist_ok=True)
        cases = {  # a weights file with no config.json beside it: the layer shapes decide
            "hidden": dict(hidden=32), "layers": dict(layers=3),
            "obs": dict(obs=PILOT_OBS_DIM + 1), "action": dict(act=PILOT_ACTION_DIM + 1)}
        for name, kw in cases.items():
            with self.subTest(name):
                path = os.path.join(bare, f"{name}.weights.h5")
                _save_net(path, **kw)
                d = os.path.join(self.tmp, f"refused-{name}")
                with self.assertRaises(ValueError):
                    train(PilotConfig(scripted_share=1.0, epochs=1, episodes_per_epoch=1, hidden=16,
                                      throttle_map="off-half"), d, init_weights=path, **QUIET)
                self.assertFalse(os.path.exists(d))
        for name, kw in {"hidden": dict(hidden=32), "layers": dict(layers=3),  # the run's config.json decides first
                         "throttle_map": dict(throttle_map="linear")}.items():
            with self.subTest("config " + name):
                d = os.path.join(self.tmp, f"refused-config-{name}")
                cfg = dict(scripted_share=1.0, epochs=1, episodes_per_epoch=1, hidden=16, throttle_map="off-half")
                cfg.update(kw)
                with self.assertRaisesRegex(ValueError, name):
                    train(PilotConfig(**cfg), d, init_weights=self.source, **QUIET)
                self.assertFalse(os.path.exists(d))

    def test_a_missing_source_is_refused(self):
        from ksp_sim.rl.train_pilot import train
        d = os.path.join(self.tmp, "refused-missing")
        with self.assertRaises(FileNotFoundError):
            train(PilotConfig(scripted_share=1.0, epochs=1, episodes_per_epoch=1, hidden=16), d,
                  init_weights=os.path.join(self.tmp, "nowhere"), **QUIET)
        self.assertFalse(os.path.exists(d))


if __name__ == "__main__":
    unittest.main()
