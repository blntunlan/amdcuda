"""Minimal `tensorrt` stand-in so MotionBricks modules import without NVIDIA packages.

Only the names that MotionBricks touches at import time exist here. Every real
TensorRT path (plan build, deserialize, enqueue) is replaced by the ONNX Runtime
engine in `mb_amd.ort_engine`, so none of these objects do any work.
"""

__version__ = "0.0-amd-stub"


class ILogger:
    class Severity(int):
        pass

    def __init__(self, *args, **kwargs):
        pass


class Logger(ILogger):
    INTERNAL_ERROR = ILogger.Severity(0)
    ERROR = ILogger.Severity(1)
    WARNING = ILogger.Severity(2)
    INFO = ILogger.Severity(3)
    VERBOSE = ILogger.Severity(4)


class IProgressMonitor:
    def __init__(self, *args, **kwargs):
        pass


class TensorIOMode:
    INPUT = "input"
    OUTPUT = "output"


class TensorLocation:
    DEVICE = "device"
    HOST = "host"


class MemoryPoolType:
    WORKSPACE = 0


class BuilderFlag:
    TF32 = 0
    FP16 = 1


def _unavailable(*args, **kwargs):
    raise RuntimeError("TensorRT is not available on this machine (AMD stub).")


Builder = Runtime = OnnxParser = _unavailable
nptype = _unavailable
init_libnvinfer_plugins = _unavailable
