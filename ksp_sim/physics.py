"""Force models."""

def drag_mps2(
    air_density_kgpm3: float,
    velocity_mps: float,
    drag_coefficient: float,
    cross_section_area_m2: float,
    mass_kg: float,
) -> float:
    """Drag deceleration in [m/s2]:  0.5 * rho * v^2 * Cd * A / m."""
    if mass_kg <= 0.0:
        return 0.0
    return 0.5 * air_density_kgpm3 * velocity_mps ** 2 * drag_coefficient * cross_section_area_m2 / mass_kg
