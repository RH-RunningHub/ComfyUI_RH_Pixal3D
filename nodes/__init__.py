import logging

_log = logging.getLogger("RunningHub.Pixal3D")

try:
    from .loader import RunningHubPixal3DModelLoader
    from .sampler import RunningHubPixal3DImageTo3D
    from .save import RunningHubPixal3DSaveGLB
except ImportError as exc:
    _log.warning("ComfyUI_RH_Pixal3D nodes failed to import: %s", exc)
    RunningHubPixal3DModelLoader = None
    RunningHubPixal3DImageTo3D = None
    RunningHubPixal3DSaveGLB = None


NODE_CLASS_MAPPINGS = {
    name: cls
    for name, cls in {
        "RunningHubPixal3DModelLoader": RunningHubPixal3DModelLoader,
        "RunningHubPixal3DImageTo3D": RunningHubPixal3DImageTo3D,
        "RunningHubPixal3DSaveGLB": RunningHubPixal3DSaveGLB,
    }.items()
    if cls is not None
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RunningHubPixal3DModelLoader": "RunningHub Pixal3D Load Model",
    "RunningHubPixal3DImageTo3D": "RunningHub Pixal3D Image to 3D",
    "RunningHubPixal3DSaveGLB": "RunningHub Pixal3D Save GLB",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
