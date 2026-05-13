try:
    from ..src.runtime import DEFAULT_IMAGE_RESOLUTION, comfy_image_to_pil, run_image_to_3d
except ImportError:
    from src.runtime import DEFAULT_IMAGE_RESOLUTION, comfy_image_to_pil, run_image_to_3d


class RunningHubPixal3DImageTo3D:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("PIXAL3D_PIPE",),
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF}),
                "resolution": (["1024", "1536"], {"default": "1024"}),
                "ss_guidance_strength": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.1}),
                "ss_guidance_rescale": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
                "ss_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "ss_rescale_t": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "shape_slat_guidance_strength": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.1}),
                "shape_slat_guidance_rescale": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "shape_slat_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "shape_slat_rescale_t": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "tex_slat_guidance_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "tex_slat_guidance_rescale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "tex_slat_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "tex_slat_rescale_t": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 20.0, "step": 0.1}),
            },
            "optional": {
                "mask": ("MASK",),
                "mesh_scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05}),
                "extend_pixel": ("INT", {"default": 0, "min": -256, "max": 256}),
                "camera_image_resolution": (
                    "INT",
                    {"default": DEFAULT_IMAGE_RESOLUTION, "min": 128, "max": 2048, "step": 16},
                ),
                "max_num_tokens": ("INT", {"default": 49152, "min": 4096, "max": 262144, "step": 1024}),
            },
        }

    RETURN_TYPES = ("PIXAL3D_ASSET", "STRING")
    RETURN_NAMES = ("asset", "camera_info")
    FUNCTION = "generate"
    CATEGORY = "RunningHub/Pixal3D"

    def generate(
        self,
        pipe,
        image,
        seed,
        resolution,
        ss_guidance_strength,
        ss_guidance_rescale,
        ss_sampling_steps,
        ss_rescale_t,
        shape_slat_guidance_strength,
        shape_slat_guidance_rescale,
        shape_slat_sampling_steps,
        shape_slat_rescale_t,
        tex_slat_guidance_strength,
        tex_slat_guidance_rescale,
        tex_slat_sampling_steps,
        tex_slat_rescale_t,
        mask=None,
        mesh_scale=1.0,
        extend_pixel=0,
        camera_image_resolution=DEFAULT_IMAGE_RESOLUTION,
        max_num_tokens=49152,
    ):
        pil_image = comfy_image_to_pil(image, mask=mask)
        asset = run_image_to_3d(
            bundle=pipe,
            image=pil_image,
            seed=seed,
            resolution=int(resolution),
            ss_guidance_strength=ss_guidance_strength,
            ss_guidance_rescale=ss_guidance_rescale,
            ss_sampling_steps=ss_sampling_steps,
            ss_rescale_t=ss_rescale_t,
            shape_slat_guidance_strength=shape_slat_guidance_strength,
            shape_slat_guidance_rescale=shape_slat_guidance_rescale,
            shape_slat_sampling_steps=shape_slat_sampling_steps,
            shape_slat_rescale_t=shape_slat_rescale_t,
            tex_slat_guidance_strength=tex_slat_guidance_strength,
            tex_slat_guidance_rescale=tex_slat_guidance_rescale,
            tex_slat_sampling_steps=tex_slat_sampling_steps,
            tex_slat_rescale_t=tex_slat_rescale_t,
            mesh_scale=mesh_scale,
            extend_pixel=extend_pixel,
            image_resolution=camera_image_resolution,
            max_num_tokens=max_num_tokens,
        )
        camera = asset.camera_params
        camera_info = (
            f"camera_angle_x={camera['camera_angle_x']:.6f}, "
            f"distance={camera['distance']:.6f}, mesh_scale={camera['mesh_scale']:.6f}"
        )
        return (asset, camera_info)
