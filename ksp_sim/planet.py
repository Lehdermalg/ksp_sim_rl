"""Celestial bodies: gravity, atmosphere, orbital velocity."""

import math

import numpy as np

from ksp_sim.constants import gravitational_constant

from enum import Enum


class Planet(object):
    def __init__(
        self,
        name: str,
        mass_kg: float,
        radius_m: float,
        sidereal_orbital_period_s: float,
        sidereal_rotation_period_s: float,
        apoapsis_m: float,
        periapsis_m: float,
        position_m: np.array,
        velocity_mps: np.array,
        pressure_p1: float = 0.0,
        pressure_p2: float = 0.0,
        pressure_p3: float = 0.0,
        altitude_cutoff_m: float = 0.0,
    ):
        self.name = name
        self.mass_kg = mass_kg
        self.radius_m = radius_m
        self.sidereal_orbital_period_s = sidereal_orbital_period_s
        self.sidereal_rotation_period_s = sidereal_rotation_period_s
        self.apoapsis_m = apoapsis_m
        self.periapsis_m = periapsis_m
        self.position_m = np.asarray(position_m, dtype=float)
        self.velocity_mps = np.asarray(velocity_mps, dtype=float)
        self.pressure_p1 = pressure_p1
        self.pressure_p2 = pressure_p2
        self.pressure_p3 = pressure_p3
        self.altitude_cutoff_m = altitude_cutoff_m

    def orbital_velocity_mps(self, altitude_m: float) -> float:
        return math.sqrt(self.gravitational_parameter / (self.radius_m + altitude_m))

    def orbital_period_s(self, semi_major_axis_m: float) -> float:
        return 2.0 * math.pi * math.sqrt(semi_major_axis_m ** 3 / self.gravitational_parameter)

    @property
    def gravitational_parameter(self) -> float:
        return self.mass_kg * gravitational_constant

    @property
    def g(self) -> float:
        return self.gravitational_parameter / self.radius_m ** 2

    def gravitational_acceleration(self, altitude_m: float) -> float:
        return self.gravitational_parameter / (self.radius_m + altitude_m) ** 2

    def air_density_kgpm3(self, altitude_m: float) -> float:
        if altitude_m >= self.altitude_cutoff_m:
            return 0.0
        if altitude_m < 0.0:
            altitude_m = 0.0
        return self.pressure_p1 * math.exp(
            -altitude_m
            * (self.pressure_p3 + self.pressure_p2 * self.g / self.gravitational_acceleration(altitude_m=altitude_m))
        )


class Planets(Enum):
    Kerbin = Planet(
        name="Kerbin",
        mass_kg=5.2915158e22,
        radius_m=600.0e3,
        sidereal_orbital_period_s=9203545,
        sidereal_rotation_period_s=21549.43,
        apoapsis_m=13599840256,
        periapsis_m=13599840256,
        position_m=np.array([0.0, 0.0]),
        velocity_mps=np.array([0.0, 0.0]),
        pressure_p1=1.225,
        pressure_p2=2.0e-4,
        pressure_p3=-1.0 / 15.0e3,
        altitude_cutoff_m=7.0e4,
    )
