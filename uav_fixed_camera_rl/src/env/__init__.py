"""Environment layer — M1a (Python mock), M1 (Flightmare), M2 target motion."""
from .target_motion import TargetMotionGenerator, MotionProfile
from .quadrotor_dynamics import QuadrotorDynamics

# Lazy import to avoid pulling in torch (via rl) when only target_motion is needed.
def _lazy_mock_env():
    from .mock_quad_env import PythonMockQuadEnv
    return PythonMockQuadEnv


def __getattr__(name):
    if name == "PythonMockQuadEnv":
        return _lazy_mock_env()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
