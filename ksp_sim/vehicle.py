"""The vehicle: what it is built from, how its parts stand, and a drawing to check both (#44).

The simulator treats the vehicle as a list of parts plus a point mass. It has no geometry
except a diameter per part, the parts facing the airflow (`cross_section_list`), and a rod
length for the moment of inertia (`Rocket.vehicle_length_m`). `build_stack` adds the one
thing a person needs to recognise the craft: which parts stand on which, as towers listed
bottom to top. The physics does not read the towers.

The drawing is naive on purpose:
- a tank's height is proportional to its propellant capacity, 7.5 m per 6400 units, so a
  Jumbo-64 is 7.5 m and an X200-32 3.75 m;
- the Twin Boar's integrated tank is drawn the same way, with its two bells below;
- the nose cones are drawn as cones; in the model they are mass only;
- the payload sits on the middle tower, under that tower's nose cone, as on the craft: a
  stack of heat shields in the game (owner, #44). In the model it is a point mass with no
  position, so its height here is nominal.

Parts flagged `jettison_when_empty` would be drawn hatched. The vehicle has none: the craft
has no decouplers, and a tank could not leave from between a Boar and the tanks above it
without the vehicle turning over (#44). Until #44 the model dropped the Jumbo-64s and
X200-32s anyway; that came with the v20 notebook.

`python -m ksp_sim.vehicle` prints the parts table; `--out FILE.png` also draws it (needs the
viz extra). `draw_vehicle` draws on a figure it is given and never touches pyplot or the
backend, like `flightplot.draw_flight`.
"""

import math
from copy import deepcopy

from ksp_sim.constants import liquid_fuel_density_kgpu, oxidizer_density_kgpu, standard_gravity_mps2
from ksp_sim.parts import (FuelTank, NoseCone, RocketMotor, engine_boar, ft_Jumbo_64, ft_x200_32,
                           nose_cone_mk7)

# The payload is a 10 t ship that flies on from low orbit; the craft then returns and makes an
# assisted landing, which is what its remaining propellant is for (owner, #44). One point mass.
PAYLOAD_KG = 10.0e3
TANK_UNITS_PER_7_5_M = 6400.0
BELL_HEIGHT_M = 1.5
NOSE_CONE_HEIGHT_M = 2.5  # drawn height; in the model a cone is mass only (#44)
PAYLOAD_TOWER = 1         # the middle tower carries the payload, under its nose cone (#44)
PAYLOAD_DRAW_HEIGHT_M = 2.0


def build_stack():
    """Three towers, each a Twin Boar with two Jumbo-64s, an X200-32 and a Mk7 nose cone above.

    Returns `(towers, part_list, cross_section_list)`. Each tower lists its parts bottom to
    top; `part_list` holds the same objects, in the order the simulator has always used
    (engines, then Jumbo-64s, then X200-32s), with the three nose cones last.

    The nose cones are 0.2 t each and mass only: drag still reads the three engine circles
    alone (#44, part 2).

    One stack, as the owner's craft is: no decouplers, nothing dropped, the payload on the
    middle tower (#44). Stage numbers only set the drain order, highest first:
      stage 2  X200-32   drained first
      stage 1  Jumbo-64  drained next
      stage 0  Twin Boar integrated propellant, drained last
    With nothing dropped the order changes no mass. The v20 notebook, which `ksp_sim` was
    ported from, also dropped the Jumbo-64s and X200-32s once empty; that gave the vehicle
    about 1080 m/s it did not have (6198 against 5120 m/s, before the nose cones). v18 drew
    from every tank in proportion. The order of the tanks in a tower is assumed.
    """
    engines = [deepcopy(engine_boar) for _ in range(3)]
    for e in engines:
        e.stage, e.jettison_when_empty = 0, False

    jumbos = [deepcopy(ft_Jumbo_64) for _ in range(6)]
    for t in jumbos:
        t.stage, t.jettison_when_empty = 1, False

    x200s = [deepcopy(ft_x200_32) for _ in range(3)]
    for t in x200s:
        t.stage, t.jettison_when_empty = 2, False

    cones = [deepcopy(nose_cone_mk7) for _ in range(3)]

    towers = [[engines[k], jumbos[2 * k], jumbos[2 * k + 1], x200s[k], cones[k]] for k in range(3)]
    part_list = engines + jumbos + x200s + cones
    cross_section_list = list(engines)  # only the three engine stacks face the airflow
    return towers, part_list, cross_section_list


def propellant_capacity_kg(part) -> float:
    if not isinstance(part, FuelTank):
        return 0.0
    return part.lf_u_cap * liquid_fuel_density_kgpu + part.ox_u_cap * oxidizer_density_kgpu


def delta_v_mps(parts, payload_kg: float, g0: float, drop: bool) -> float:
    """Rocket equation over a full load, at the engines' mean vacuum Isp.

    With `drop`, stages burn from the highest number down and parts flagged
    `jettison_when_empty` leave once their stage is burnt, as `Rocket` flies them. Without it,
    the whole stack goes to orbit, which is what `Rocket.dv_remaining_mps` assumes.
    """
    engines = [p for p in parts if isinstance(p, RocketMotor)]
    if not engines:
        return 0.0
    ve = sum(e.isp_vac for e in engines) / len(engines) * g0
    mass = payload_kg + sum(p.mass_kg + propellant_capacity_kg(p) for p in parts)
    if not drop:
        return ve * math.log(mass / (mass - sum(propellant_capacity_kg(p) for p in parts)))
    dv = 0.0
    for stage in sorted({p.stage for p in parts}, reverse=True):
        in_stage = [p for p in parts if p.stage == stage]
        burnt = mass - sum(propellant_capacity_kg(p) for p in in_stage)
        dv += ve * math.log(mass / burnt)
        mass = burnt - sum(p.mass_kg for p in in_stage if p.jettison_when_empty)
    return dv


def describe(towers, payload_kg: float, vehicle_length_m: float, g0: float) -> str:
    """The parts table, bottom of a tower first, with totals and delta-v both ways."""
    parts = [p for tower in towers for p in tower]
    rows, seen = [], {}
    for p in towers[0]:
        n = sum(1 for q in parts if q.name == p.name)
        if p.name in seen:
            continue
        seen[p.name] = True
        if not isinstance(p, FuelTank):
            rows.append(f"  {n} x {p.name:<30} dry {p.mass_kg / 1e3:5.1f} t  mass only")
            continue
        fate = "dropped when empty" if p.jettison_when_empty else "kept"
        rows.append(f"  {n} x {p.name:<30} dry {p.mass_kg / 1e3:5.1f} t  propellant "
                    f"{propellant_capacity_kg(p) / 1e3:5.1f} t  stage {p.stage}  {fate}")
    dry = payload_kg + sum(p.mass_kg for p in parts)
    wet = dry + sum(propellant_capacity_kg(p) for p in parts)
    tower_names = " / ".join(p.name.replace("Rockomax ", "").replace(" Fuel Tank", "")
                             for p in towers[0])
    return "\n".join(
        [f"{len(towers)} towers, bottom to top: {tower_names} (tank order assumed)"]
        + rows
        + [f"  payload: {payload_kg / 1e3:.1f} t, one point mass",
           "  not modelled: the nose cones' effect on drag (Cd 0.2 on the three engine circles)",
           f"  pad {wet / 1e3:.1f} t, dry {dry / 1e3:.1f} t; moment of inertia from a "
           f"{vehicle_length_m:.0f} m uniform rod",
           f"  delta-v (vacuum Isp): {_delta_v_text(parts, payload_kg, g0)}"])


def _delta_v_text(parts, payload_kg: float, g0: float) -> str:
    one_stack = delta_v_mps(parts, payload_kg, g0, drop=False)
    if not any(p.jettison_when_empty for p in parts):
        return f"{one_stack:.0f} m/s, one stack"
    return (f"{one_stack:.0f} m/s as one stack, {delta_v_mps(parts, payload_kg, g0, drop=True):.0f} "
            f"m/s with the drops the model makes")


def _part_height_m(part) -> float:
    units = getattr(part, "lf_u_cap", 0.0) + getattr(part, "ox_u_cap", 0.0)
    return max(units / TANK_UNITS_PER_7_5_M * 7.5, 0.5)


def draw_vehicle(fig, towers, payload_kg: float, vehicle_length_m: float, g0: float):
    """Draw the towers side by side on `fig`; return the axes."""
    from matplotlib.patches import Patch, Polygon, Rectangle

    ax = fig.add_subplot(1, 1, 1)
    stage_colours = {0: "#9fb7d9", 1: "#f2c38f", 2: "#c9e2b3"}
    top = 0.0
    for k, tower in enumerate(towers):
        d = tower[0].size.value
        x0 = (k - (len(towers) - 1) / 2.0) * d - d / 2.0
        y = BELL_HEIGHT_M
        for p in (q for q in tower if not isinstance(q, NoseCone)):
            h = _part_height_m(p)
            ax.add_patch(Rectangle((x0, y), d, h, facecolor=stage_colours.get(p.stage, "#dddddd"),
                                   edgecolor="black", hatch="//" if p.jettison_when_empty else None,
                                   label="part"))
            if isinstance(p, RocketMotor):  # two bells under a Twin Boar
                for bx in (x0 + 0.15 * d, x0 + 0.55 * d):
                    ax.add_patch(Polygon([(bx + 0.05 * d, y), (bx + 0.25 * d, y),
                                          (bx + 0.3 * d, y - BELL_HEIGHT_M), (bx, y - BELL_HEIGHT_M)],
                                         closed=True, facecolor="#777777", edgecolor="black"))
            if k == len(towers) - 1:
                fate = "dropped when empty" if p.jettison_when_empty else "kept"
                ax.annotate(f"{p.name}\n{p.mass_kg / 1e3:.1f} t dry + {propellant_capacity_kg(p) / 1e3:.0f} t "
                            f"propellant, stage {p.stage}, {fate}",
                            (x0 + d, y + h / 2.0), xytext=(x0 + d + 1.0, y + h / 2.0),
                            va="center", fontsize=7)
            y += h
        if k == PAYLOAD_TOWER:
            ax.add_patch(Rectangle((x0, y), d, PAYLOAD_DRAW_HEIGHT_M, facecolor="#cccccc",
                                   edgecolor="#555555", linestyle="--", label="payload"))
            ax.annotate(f"payload, {payload_kg / 1e3:.0f} t: heat shields in the game;\n"
                        "one point mass in the model, no position",
                        (x0, y + PAYLOAD_DRAW_HEIGHT_M / 2.0),
                        xytext=(x0 - 1.0 - (len(towers) // 2) * d, y + PAYLOAD_DRAW_HEIGHT_M / 2.0 + 2.0),
                        ha="right", va="center", fontsize=7,
                        arrowprops=dict(arrowstyle="-", color="#555555", linewidth=0.8))
            y += PAYLOAD_DRAW_HEIGHT_M
        for cone in (q for q in tower if isinstance(q, NoseCone)):
            tip = (x0 + d / 2.0, y + NOSE_CONE_HEIGHT_M)
            ax.add_patch(Polygon([(x0, y), (x0 + d, y), tip], closed=True, facecolor="#e8b4b4",
                                 edgecolor="black", label="nose cone"))
            if k == len(towers) - 1:
                mid = y + NOSE_CONE_HEIGHT_M / 2.0
                ax.annotate(f"{cone.name}\n{cone.mass_kg / 1e3:.1f} t, mass only (drag not modelled)",
                            (x0 + d * 0.75, mid), xytext=(x0 + d + 1.0, mid), va="center", fontsize=7)
            y += NOSE_CONE_HEIGHT_M
        top = max(top, y)

    half_width = len(towers) * towers[0][0].size.value / 2.0
    ax.plot([-half_width - 0.6] * 2, [0.0, vehicle_length_m], color="#444444", linewidth=1)
    ax.text(-half_width - 0.8, vehicle_length_m, f"{vehicle_length_m:.0f} m: the rod\nthe moment of\n"
            "inertia assumes", ha="right", va="top", fontsize=7)
    ax.axhline(0.0, color="#999999", linewidth=0.8)

    parts = [p for tower in towers for p in tower]
    wet = payload_kg + sum(p.mass_kg + propellant_capacity_kg(p) for p in parts)
    drops = any(p.jettison_when_empty for p in parts)
    ax.set_title(f"Vehicle as ksp_sim builds it: {wet / 1e3:.1f} t on the pad, "
                 f"{_delta_v_text(parts, payload_kg, g0)}\n"
                 + ("the craft has no decouplers: the hatched drops are the model's (#44)\n" if drops
                    else "one stack, nothing dropped, as on the craft (#44)\n")
                 + "naive: tank height from propellant capacity, tank order assumed", fontsize=9)
    handles = [Patch(facecolor="white", edgecolor="black", hatch="//", label="dropped when empty")] if drops else []
    ax.legend(handles=handles
              + [Patch(facecolor="#e8b4b4", edgecolor="black", label="nose cone (mass only)")]
              + [Patch(facecolor=c, edgecolor="black", label=f"stage {s} (drain order, highest first)")
                 for s, c in sorted(stage_colours.items())],
              loc="lower left", fontsize=7)
    ax.set_xlim(-half_width - 14.0, half_width + 20.0)
    ax.set_ylim(-1.0, max(top, vehicle_length_m) + 2.0)
    ax.set_aspect("equal")
    ax.set_xlabel("m")
    ax.set_ylabel("m")
    return ax


def main(argv=None) -> int:
    """`python -m ksp_sim.vehicle [--out FILE.png]`: print the vehicle the environment builds,
    and draw it."""
    import argparse

    from ksp_sim.environment import Environment

    parser = argparse.ArgumentParser(prog="python -m ksp_sim.vehicle", description=main.__doc__)
    parser.add_argument("--out", help="write the drawing to this file (needs the viz extra)")
    args = parser.parse_args(argv)

    env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True, max_steps=1, seed=0)
    ship = env.ship
    print(describe(env.towers, ship.mass_kg, ship.vehicle_length_m, standard_gravity_mps2))
    if args.out:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(9, 8))
        draw_vehicle(fig, env.towers, ship.mass_kg, ship.vehicle_length_m, standard_gravity_mps2)
        fig.savefig(args.out, dpi=120, bbox_inches="tight")
        print(f"drawing: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
