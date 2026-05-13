try:
    from ..src.runtime import load_bundle
except ImportError:
    from src.runtime import load_bundle


class RunningHubPixal3DModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "attention_backend": (
                    ["flash_attn", "flash_attn_3", "sdpa", "xformers", "naive"],
                    {"default": "flash_attn"},
                ),
                "sparse_conv_backend": (
                    ["flex_gemm", "spconv", "torchsparse", "none"],
                    {"default": "flex_gemm"},
                ),
                "low_vram": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("PIXAL3D_PIPE",)
    RETURN_NAMES = ("pipe",)
    FUNCTION = "load_model"
    CATEGORY = "RunningHub/Pixal3D"

    def load_model(
        self,
        attention_backend: str,
        sparse_conv_backend: str,
        low_vram: bool,
    ):
        bundle = load_bundle(
            model_path="",
            moge_model_name="",
            attention_backend=attention_backend,
            sparse_conv_backend=sparse_conv_backend,
            low_vram=low_vram,
        )
        return (bundle,)
