"""Physical constants and propellant properties."""

gravitational_constant = 6.6743e-11  # [m3/kg s2]
# Standard gravity: Isp is defined with it, on every planet. The Twin Boar's thrust over its
# mass flow implies 9.8065. Not Kerbin's surface gravity, 9.8103 (#48).
standard_gravity_mps2 = 9.80665  # [m/s2]

# Liquid fuel
liquid_fuel_cpu = 0.80
liquid_fuel_cpkg = 0.16
liquid_fuel_density_kgpu = 5.0

# Oxidizer
oxidizer_cpu = 0.18
oxidizer_cpkg = 0.04
oxidizer_density_kgpu = 5.0
