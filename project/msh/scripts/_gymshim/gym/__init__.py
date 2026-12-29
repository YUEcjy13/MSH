"""Classic ``gym`` -> ``gymnasium`` shim.

The bundled BFCL environment (third_party/EnvAsScaffold/.../bfcl) imports the
old ``gym`` package, but the cluster image only ships ``gymnasium`` and the
login node currently has no PyPI access.  BFCL only touches ``gym.Env`` and
``gym.spaces.{Text,Dict}``, so a thin re-export is enough.  This shim is added
to PYTHONPATH for the BFCL jobs and changes no behaviour beyond module identity.
"""
from gymnasium import *  # noqa: F401,F403
from gymnasium import Env, error, spaces  # noqa: F401
from gymnasium.spaces import Box, Dict, Discrete, Text  # noqa: F401

__version__ = "0.26.0-gymnasium-shim"
