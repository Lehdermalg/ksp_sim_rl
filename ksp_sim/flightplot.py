"""The flight figure: what `Environment.plot_graphs` draws, for one recorded episode.

`draw_flight` draws on a figure it is given and never touches pyplot or the backend, so it
renders headless and in a notebook alike. The environment records one row per step when
`record_table` is on (`Environment.add_table_row`); this reads those rows.

Panels:
- **Trajectory** in km, with the planet, the top of the atmosphere, the target orbit, and the
  engine-on stretches highlighted; a one-step burn gets a dot, since a line through a single
  point draws nothing. A flight from the pad gets a second panel below it: the
  ascent profile, altitude against distance downrange.
- **Orbit**: altitude, apoapsis and periapsis against the target and the top of the atmosphere.
- **Orbit, zoomed**: metres off target, from the start of circularisation, over +-6 km so
  that it shows the whole 5 km band the scripted trims act on.
- **Attitude** from local vertical (-180..180 deg) and from prograde (-90..270 deg, so that
  holding retrograde is a steady 180 instead of a line flicking between the two edges), with
  each line broken where it wraps instead of jumping across the axis.
- **Throttle**, with the eccentricity on a log scale and the delta-v left.

Phases (ascent / coast / circularise) are shaded when the episode has them.
"""

import math

import numpy as np

PHASE_COLOURS = (("ascent", "#d9ead3"), ("coast", "#fff2cc"), ("circularise", "#dfe7f5"))


def _break_at_wraps(t: np.ndarray, deg: np.ndarray):
    """`(t, deg)` with a NaN inserted between two samples wherever the angle wraps, so the line
    breaks there instead of crossing the axis. Every sample is kept."""
    t, a = np.asarray(t, dtype=float), np.asarray(deg, dtype=float)
    wraps = np.flatnonzero(np.abs(np.diff(a)) > 180.0) + 1
    return (np.insert(t, wraps, 0.5 * (t[wraps - 1] + t[wraps])),
            np.insert(a, wraps, np.nan))


def _from_prograde(deg: np.ndarray) -> np.ndarray:
    """An off-prograde angle in [-90, 270): retrograde is 180 deg whichever side it is on."""
    return (np.asarray(deg, dtype=float) + 90.0) % 360.0 - 90.0


def _isolated(on: np.ndarray) -> np.ndarray:
    """Rows where the engine is on but off in both neighbours: one-step burns."""
    before = np.concatenate(([False], on[:-1]))
    after = np.concatenate((on[1:], [False]))
    return on & ~before & ~after


def flight_columns(env) -> dict:
    """The recorded rows as named arrays (SI units unless the name says otherwise)."""
    data = np.array(env.rows, dtype=float)
    col = {name: data[:, i] for i, name in enumerate(env.table_field_names)}
    phases = np.array(getattr(env, "row_phases", [None] * len(data)), dtype=object)
    r, phi = col["R [m]"], np.deg2rad(col["phi [deg]"])
    return {
        "t": col["Time [s]"], "x": r * np.cos(phi), "y": r * np.sin(phi),
        "alt": col["Alt [m]"], "ra": col["Ra [km]"] * 1e3, "rp": col["Rp [km]"] * 1e3,
        "e": col["e"], "throttle": col["Throttle"], "attitude_deg": col["Thrust phi [deg]"],
        "off_prograde_deg": col["Off prograde [deg]"], "dv_left": col["dV left [m/s]"],
        "phase": phases,
    }


def draw_flight(env, fig):
    """Draw the recorded episode of `env` on `fig` (a matplotlib Figure). Returns `fig`."""
    from matplotlib.patches import Circle
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    d = flight_columns(env)
    t, on = d["t"], d["throttle"] > 0.0
    single = _isolated(on)
    R, ATM, TGT = env.planet.radius_m, env.planet.altitude_cutoff_m, env.target_alt_m
    km = 1e-3
    has_phases = any(p is not None for p in d["phase"])
    circularise = np.flatnonzero(d["phase"] == "circularise")
    t_circ = t[circularise[0]] if len(circularise) else t[0]

    def shade(ax):
        if not has_phases:
            return
        for name, colour in PHASE_COLOURS:
            idx = np.flatnonzero(d["phase"] == name)
            if len(idx):
                ax.axvspan(t[idx[0]], t[idx[-1]], color=colour, alpha=0.6, lw=0)

    grid = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.28, width_ratios=(1.35, 1.0, 1.0))

    # ---- trajectory, and for a flight from the pad a zoom on the launch below it
    from_pad = d["alt"][0] < 1.0e3

    def trajectory(ax):
        ax.add_patch(Circle((0, 0), R * km, color="#6fa8dc", alpha=0.7))
        ax.add_patch(Circle((0, 0), (R + ATM) * km, fill=False, ec="#6fa8dc", ls=":", lw=1.2,
                            label=f"top of atmosphere ({ATM * km:.0f} km)"))
        ax.add_patch(Circle((0, 0), (R + TGT) * km, fill=False, ec="red", ls="--", lw=0.8,
                            label=f"target ({TGT * km:.0f} km)"))
        ax.plot(d["x"] * km, d["y"] * km, color="0.3", lw=0.8, label="coasting")
        ax.plot(d["x"] * km, np.where(on, d["y"], np.nan) * km, color="orangered", lw=2.5,
                label="engine on")
        if single.any():
            ax.plot(d["x"][single] * km, d["y"][single] * km, ls="none", marker="o", ms=3,
                    color="orangered", label="one-step burn")
        ax.set_aspect("equal"); ax.set_xlabel("km"); ax.set_ylabel("km")

    ax = fig.add_subplot(grid[0, 0] if from_pad else grid[:, 0])
    trajectory(ax)
    r_max = np.nanmax(np.hypot(d["x"], d["y"]))
    lim = max(min(r_max, 3.0 * (R + TGT)), R + TGT) * km * 1.12
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"Trajectory ({env.terminated_reason})")
    if from_pad:
        first = t <= (t_circ + 60.0 if len(circularise) else t[0] + 300.0)
        angle = np.unwrap(np.arctan2(d["y"], d["x"]))
        downrange = (angle - angle[0]) * R * km              # along the surface
        launch = fig.add_subplot(grid[1, 0])
        launch.plot(downrange[first], d["alt"][first] * km, color="0.3", lw=0.8, label="coasting")
        launch.plot(downrange[first], np.where(on, d["alt"], np.nan)[first] * km, color="orangered",
                    lw=2.5, label="engine on")
        launch.plot(downrange[first & single], d["alt"][first & single] * km, ls="none",
                    marker="o", ms=3, color="orangered")
        launch.axhline(TGT * km, color="red", ls="--", lw=0.8, label=f"target {TGT * km:.0f} km")
        launch.axhline(ATM * km, color="#3d85c6", ls=":", lw=1.2, label=f"atmosphere {ATM * km:.0f} km")
        launch.set_xlabel("downrange [km]"); launch.set_ylabel("altitude [km]")
        launch.set_ylim(0, max(1.15 * TGT * km, np.nanmax(d["alt"][first]) * km * 1.05))
        launch.grid(alpha=0.3); launch.legend(fontsize=8, loc="lower right")
        launch.set_title(f"Ascent profile: the first {t[first][-1]:.0f} s")

    # ---- orbit
    a1 = fig.add_subplot(grid[0, 1]); shade(a1)
    a1.plot(t, d["alt"] * km, "k", label="altitude")
    a1.plot(t, (d["ra"] - R) * km, color="purple", label="apoapsis")
    a1.plot(t, (d["rp"] - R) * km, color="orange", label="periapsis")
    a1.axhline(TGT * km, color="red", ls="--", lw=0.8, label=f"target {TGT * km:.0f} km")
    a1.axhline(ATM * km, color="#3d85c6", ls=":", lw=1.2, label=f"atmosphere {ATM * km:.0f} km")
    a1.set_ylim(-10, max(110.0, 1.5 * TGT * km)); a1.set_ylabel("altitude [km]")
    a1.set_title("Orbit" + (" (shading: ascent / coast / circularise)" if has_phases else ""))
    a1.legend(loc="lower right", fontsize=8, ncol=2)

    # ---- orbit, zoomed on the target
    a2 = fig.add_subplot(grid[0, 2]); shade(a2)
    a2.plot(t, d["ra"] - R - TGT, color="purple", label="apoapsis − target")
    a2.plot(t, d["rp"] - R - TGT, color="orange", label="periapsis − target")
    a2.axhline(ATM - TGT, color="#3d85c6", ls=":", label="atmosphere")
    a2.axhline(0.0, color="red", ls="--", lw=0.8)
    band = max(6000.0, TGT - ATM + 1000.0)   # the trims' 5 km band and the atmosphere
    a2.set_ylim(-band, band); a2.set_xlim(max(t[0], t_circ - 20.0), t[-1])
    a2.set_ylabel("m from target"); a2.set_title("Orbit, zoomed: metres off target")
    a2.legend(fontsize=8, loc="lower right")

    # ---- attitude
    a3 = fig.add_subplot(grid[1, 1], sharex=a1); shade(a3)
    a3.plot(*_break_at_wraps(t, d["attitude_deg"]), color="tab:blue", lw=1, label="from local vertical")
    a3.plot(*_break_at_wraps(t, _from_prograde(d["off_prograde_deg"])), color="tab:green", lw=1,
            label="from prograde (180 = retrograde)")
    a3.yaxis.set_major_locator(MultipleLocator(45)); a3.yaxis.set_minor_locator(MultipleLocator(15))
    a3.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}°")); a3.set_ylim(-185, 275)
    a3.grid(which="minor", alpha=0.15)
    a3.set_title("Thrust axis [°]: lines break where they wrap instead of jumping")
    a3.legend(fontsize=8, loc="lower left"); a3.set_xlabel("time [s]")

    # ---- throttle, eccentricity, delta-v
    a4 = fig.add_subplot(grid[1, 2], sharex=a1); shade(a4)
    a4.fill_between(t, d["throttle"], step="post", color="orangered", alpha=0.6, label="throttle [%]")
    a4.set_ylim(0, 105); a4.set_ylabel("throttle [%]"); a4.set_xlabel("time [s]")
    b4 = a4.twinx()
    b4.semilogy(t, np.clip(d["e"], 1e-5, None), color="red", lw=1, label="eccentricity (log)")
    b4.set_ylim(1e-5, 2.0)
    c4 = a4.twinx(); c4.spines["right"].set_position(("axes", 1.14))
    c4.plot(t, d["dv_left"], color="k", lw=1, label="dV left [m/s]"); c4.set_ylabel("dV left [m/s]")
    handles, labels = [], []
    for a in (a4, b4, c4):
        h, lab = a.get_legend_handles_labels(); handles += h; labels += lab
    a4.legend(handles, labels, fontsize=8, loc="center right")
    a4.set_title("Throttle, eccentricity (log), dV left")

    for a in (a1, a2, a3, a4):
        a.grid(alpha=0.3, which="major")

    s = env.ship
    ra = f"{(s.r_apoapsis - R) * km:.2f}" if math.isfinite(s.r_apoapsis) else "∞"
    fig.suptitle(f"{env.terminated_reason}: ra/rp {ra}/{(s.r_periapsis - R) * km:.2f} km, "
                 f"e {s.eccentricity:.5f}, dV left {s.dv_remaining_mps(env.planet):.0f} m/s, "
                 f"{t[-1]:.0f} s", fontsize=11)
    return fig
