import os

try:
    from ..src.runtime import export_asset_to_glb
except ImportError:
    from src.runtime import export_asset_to_glb


class RunningHubPixal3DSaveGLB:
    def __init__(self):
        self.type = "output"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "asset": ("PIXAL3D_ASSET",),
                "decimation_target": ("INT", {"default": 200000, "min": 1000, "max": 2000000, "step": 1000}),
                "texture_size": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 256}),
                "remesh": ("BOOLEAN", {"default": True}),
                "filename_prefix": ("STRING", {"default": "3d/Pixal3D", "multiline": False}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("glb_path",)
    FUNCTION = "save"
    CATEGORY = "RunningHub/Pixal3D"
    OUTPUT_NODE = True

    def save(self, asset, decimation_target, texture_size, remesh, filename_prefix):
        import folder_paths

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
        )
        file_name = f"{filename}_{counter:05}_.glb"
        output_path = os.path.join(full_output_folder, file_name)
        export_asset_to_glb(
            asset=asset,
            output_path=output_path,
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=remesh,
        )
        rel_path = os.path.join(subfolder, file_name) if subfolder else file_name
        result = {"filename": file_name, "subfolder": subfolder, "type": "output"}
        return {"ui": {"3d": [result]}, "result": (rel_path,)}
