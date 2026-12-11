"""The vehicle the environment builds, and its drawing (#44)."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from ksp_sim.constants import standard_gravity_mps2
from ksp_sim.environment import Environment
from ksp_sim.parts import NoseCone, RocketMotor
from ksp_sim.vehicle import build_stack, delta_v_mps, describe, main

try:
    import matplotlib
except ImportError:  # the viz extra is optional
    matplotlib = None


def _env():
    return Environment(model=None, reinforcement_learning=False, going_to_orbit=True, max_steps=1, seed=0)


class TestStack(unittest.TestCase):
    def test_towers_are_the_parts_the_ship_flies(self):
        """The drawing reads the environment's own objects, so it cannot show another vehicle."""
        env = _env()
        in_towers = [p for tower in env.towers for p in tower]
        self.assertEqual(len(in_towers), len(env.ship.part_list))
        self.assertEqual({id(p) for p in in_towers}, {id(p) for p in env.ship.part_list})

    def test_three_towers_each_standing_on_a_twin_boar(self):
        towers, part_list, cross_section_list = build_stack()
        self.assertEqual(len(towers), 3)
        for tower in towers:
            self.assertIsInstance(tower[0], RocketMotor)
            self.assertEqual(tower[0].name, "Twin Boar Engine")
            self.assertFalse(any(isinstance(p, RocketMotor) for p in tower[1:]))
        self.assertEqual(cross_section_list, [t[0] for t in towers])

    def test_nothing_is_dropped(self):
        """The craft is one stack with no decouplers: a tank between a Twin Boar and the tanks
        above it cannot leave without the vehicle turning over (#44). The port from v20 dropped
        the Jumbo-64s and X200-32s when empty."""
        _, part_list, _ = build_stack()
        self.assertFalse([p.name for p in part_list if p.jettison_when_empty])

    def test_each_tower_wears_a_mk7_nose_cone(self):
        """The craft has three nose cones, one per tower, most likely the Mk7 (owner, #44). The
        model had none: 0.6 t missing. They are mass only and add no drag area."""
        towers, part_list, cross_section_list = build_stack()
        for tower in towers:
            self.assertIsInstance(tower[-1], NoseCone)
            self.assertEqual(tower[-1].name, "Protective Rocket Nose Cone Mk7")
            self.assertEqual(tower[-1].mass_kg, 200.0)
            self.assertEqual(tower[-1].size.value, 2.5)
        self.assertFalse([p for p in cross_section_list if isinstance(p, NoseCone)])

    def test_part_order_is_unchanged(self):
        """The simulator's part order (engines, Jumbo-64s, X200-32s) is kept; the nose cones
        come last."""
        _, part_list, _ = build_stack()
        names = [p.name for p in part_list]
        self.assertEqual(names, ["Twin Boar Engine"] * 3 + ["Rockomax Jumbo-64 Fuel Tank"] * 6
                         + ["Rockomax X200-32 Fuel Tank"] * 3 + ["Protective Rocket Nose Cone Mk7"] * 3)

    def test_delta_v_as_one_stack_is_what_the_ship_reports(self):
        """`Rocket.dv_remaining_mps` assumes nothing is dropped, which is now the vehicle (#44).
        The v20 port dropped the Jumbo-64s and X200-32s: about 1080 m/s more than the craft has."""
        env = _env()
        parts = env.ship.part_list
        one_stack = delta_v_mps(parts, env.ship.mass_kg, standard_gravity_mps2, drop=False)
        self.assertAlmostEqual(one_stack, env.ship.dv_remaining_mps(env.planet), delta=0.5)
        self.assertEqual(delta_v_mps(parts, env.ship.mass_kg, standard_gravity_mps2, drop=True), one_stack)
        v20 = [p.jettison_when_empty or p.stage > 0 for p in parts]
        for p, flag in zip(parts, v20):
            p.jettison_when_empty = flag
        self.assertGreater(delta_v_mps(parts, env.ship.mass_kg, standard_gravity_mps2, drop=True), one_stack + 900.0)

    def test_description_totals(self):
        env = _env()
        text = describe(env.towers, env.ship.mass_kg, env.ship.vehicle_length_m, standard_gravity_mps2)
        self.assertIn("pad 408.1 t, dry 72.1 t", text)
        self.assertIn("3 x Protective Rocket Nose Cone Mk7", text)
        self.assertIn("not modelled: the nose cones' effect on drag", text)
        self.assertIn("6 x Rockomax Jumbo-64 Fuel Tank", text)


@unittest.skipIf(matplotlib is None, "needs the viz extra")
class TestDrawing(unittest.TestCase):
    def test_draws_every_part_and_hatches_none(self):
        from matplotlib.figure import Figure

        from ksp_sim.vehicle import draw_vehicle

        env = _env()
        backend = matplotlib.get_backend()
        ax = draw_vehicle(Figure(), env.towers, env.ship.mass_kg, env.ship.vehicle_length_m, standard_gravity_mps2)
        self.assertEqual(matplotlib.get_backend(), backend, "drawing changed the backend")
        parts = [p for p in ax.patches if p.get_label() == "part"]
        self.assertEqual(len(parts), 12)
        self.assertEqual(sum(1 for p in parts if p.get_hatch()), 0, "nothing is dropped (#44)")
        payload = [p for p in ax.patches if p.get_label() == "payload"]
        self.assertEqual(len(payload), 1, "the payload is drawn once, on the middle tower")
        middle = [p for p in parts if abs(p.get_x() + p.get_width() / 2.0) < 1e-9]
        self.assertAlmostEqual(payload[0].get_y(), max(p.get_y() + p.get_height() for p in middle))
        cones = [p for p in ax.patches if p.get_label() == "nose cone"]
        self.assertEqual(len(cones), 3, "one nose cone per tower")
        bases = sorted(min(y for _, y in c.get_xy()) for c in cones)
        self.assertAlmostEqual(bases[-1], payload[0].get_y() + payload[0].get_height(),
                               msg="the middle cone stands on the payload")
        self.assertLess(bases[0], bases[-1])

    def test_command_line_writes_the_drawing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "vehicle.png")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["--out", out]), 0)
            self.assertGreater(os.path.getsize(out), 10_000)
            self.assertIn("pad 408.1 t", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
