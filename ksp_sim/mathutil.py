"""Small vector and angle helpers.

`cross2d` replaces `np.cross` on 2-D vectors, which NumPy 2.0 deprecated and later
versions reject.
"""

import math

import numpy as np

def norm2(v) -> float:
    """`float(np.linalg.norm(v))` for a 1-D vector, bit for bit, without NumPy's argument
    handling, which dominated the simulator's step time.

    For a 1-D float64 vector, `np.linalg.norm` returns `sqrt(v.dot(v))`; this does the same,
    and `math.sqrt` and NumPy's `sqrt` are both IEEE square roots. Anything else (lists,
    integer or float32 arrays) goes to NumPy, which has its own rules for them."""
    if isinstance(v, np.ndarray) and v.dtype == np.float64 and v.ndim == 1:
        return math.sqrt(v.dot(v))
    return float(np.linalg.norm(v))


def normalize(v):
    v = np.asarray(v, dtype=float)
    norm = norm2(v)
    if norm < 1e-12:
        return np.zeros_like(v)
    return v / norm


def wrap_pi(angle: float) -> float:
    """Wrap an angle to (-pi, +pi]. Needed once attitude is integrated rather than set."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def cross2d(a, b) -> float:
    """z-component of the 3-D cross product of two 2-D vectors."""
    return float(a[0] * b[1] - a[1] * b[0])


def wrap_angle(a: float) -> float:
    """Fold an angle into (-pi, +pi]."""
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def angle_of(v) -> float:
    """Inertial-frame direction of a 2-D vector, in (-pi, +pi]."""
    return float(math.atan2(v[1], v[0]))


class Point(object):
    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float):
        self.x = float(x)
        self.y = float(y)

    def __add__(self, other):
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other):
        return Point(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float):
        return Point(self.x * scalar, self.y * scalar)

    def __eq__(self, other):
        return isinstance(other, Point) and self.x == other.x and self.y == other.y

    def __repr__(self):
        return f"Point({self.x}, {self.y})"

    @property
    def length(self) -> float:
        return math.hypot(self.x, self.y)
