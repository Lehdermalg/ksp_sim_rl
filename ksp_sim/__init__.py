"""ksp_sim: a 2-D Kerbal-style orbital simulator.

Modules, bottom-up:

- `constants`, `physics`, `mathutil`: constants, drag, vector and angle helpers
- `planet`: gravity, atmosphere, orbital velocity
- `parts`: tanks and engines (with gimbal ranges), the stock catalogue
- `rocket`: the vehicle, its steering authority, staging and the integrator
- `controls`: the action space (throttle and pitch rate, both rates rather than setpoints)
- `reward`: reward shaping
- `environment`: episodes, curriculum, observations; model-agnostic
- `baselines`: scripted controllers that prove each task is flyable
"""

__version__ = "0.2.0"
