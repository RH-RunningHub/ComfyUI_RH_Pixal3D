from __future__ import annotations

import gc
import logging
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

import torch

logger = logging.getLogger("RunningHub.Pixal3D")

DEFAULT_MODEL_PATH = ""
DEFAULT_MOGE_MODEL = ""
DEFAULT_IMAGE_RESOLUTION = 512

IMAGE_COND_CONFIGS = {
    "ss": {
        "model_name": "",
        "image_size": 512,
        "grid_resolution": 16,
    },
    "shape_512": {
        "model_name": "",
        "image_size": 512,
        "grid_resolution": 32,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "shape_1024": {
        "model_name": "",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "tex_1024": {
        "model_name": "",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 1024,
    },
}

@dataclass
class Pixal3DBundle:
    pipeline: Any
    moge_model: Any
    device: str


@dataclass
class Pixal3DAsset:
    mesh: Any
    pipeline: Any
    resolution: int
    camera_params: Dict[str, float]


def _plugin_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ensure_project_path() -> None:
    root = _plugin_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def _configure_environment(attention_backend: str, sparse_conv_backend: str) -> None:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["ATTN_BACKEND"] = attention_backend
    os.environ["SPARSE_ATTN_BACKEND"] = attention_backend
    os.environ["SPARSE_CONV_BACKEND"] = sparse_conv_backend
    os.environ.setdefault(
        "FLEX_GEMM_AUTOTUNE_CACHE_PATH",
        os.path.join(_plugin_root(), "autotune_cache.json"),
    )
    os.environ.setdefault("FLEX_GEMM_AUTOTUNER_VERBOSE", "1")


def _models_dir() -> str:
    import folder_paths

    return folder_paths.models_dir


def _require_existing_path(path: str, label: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{label} not found: {path}. Download the required Pixal3D model files "
            "manually before running this node; RunningHub onboarding forbids "
            "automatic model downloads during execution."
        )
    return path


def _resolve_model_path(model_path: str) -> str:
    model_path = (model_path or "").strip()
    if model_path:
        return _require_existing_path(model_path, "Pixal3D pipeline model path")

    local_path = os.path.join(_models_dir(), "Pixal3D")
    return _require_existing_path(local_path, "Pixal3D pipeline model path")


def _resolve_moge_model_path(moge_model_name: str) -> str:
    moge_model_name = (moge_model_name or "").strip()
    if moge_model_name:
        if os.path.isdir(moge_model_name):
            checkpoint_path = os.path.join(moge_model_name, "model.pt")
            if os.path.exists(checkpoint_path):
                return checkpoint_path
        return _require_existing_path(moge_model_name, "MoGe model path")

    return _require_existing_path(
        os.path.join(_models_dir(), "MoGe", "moge-2-vitl", "model.pt"),
        "MoGe model path",
    )


def _resolve_dinov3_model_path() -> str:
    return _require_existing_path(
        os.path.join(_models_dir(), "DINOv3", "dinov3-vitl16-pretrain-lvd1689m"),
        "DINOv3 model path",
    )


def _resolve_birefnet_model_path() -> str:
    base_path = os.path.join(_models_dir(), "BiRefNet")
    transformers_path = os.path.join(base_path, "RMBG-2.0")
    if os.path.exists(os.path.join(transformers_path, "config.json")):
        return transformers_path
    return _require_existing_path(base_path, "BiRefNet model path")


def _resolve_naf_repo_path() -> str:
    return _require_existing_path(
        os.path.join(_models_dir(), "NAF"),
        "NAF torch hub repo path",
    )


def _build_image_cond_model(config: dict):
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
        DinoV3ProjFeatureExtractor,
    )

    model = DinoV3ProjFeatureExtractor(**config)
    model.eval()
    return model


def _load_moge_model(device: str, model_name: str):
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(model_name).to(device)
    model.eval()
    return model


def _move_image_cond_models(pipeline: Any, device: str, low_vram: bool) -> None:
    attrs = (
        "image_cond_model_ss",
        "image_cond_model_shape_512",
        "image_cond_model_shape_1024",
        "image_cond_model_tex_1024",
    )
    for attr in attrs:
        model = getattr(pipeline, attr, None)
        if model is None:
            continue
        if low_vram:
            model.cpu()
        else:
            model.to(device)


def unload_models() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_bundle(
    model_path: str,
    moge_model_name: str,
    attention_backend: str,
    sparse_conv_backend: str,
    low_vram: bool,
) -> Pixal3DBundle:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("Pixal3D requires CUDA for practical inference.")

    resolved_model_path = _resolve_model_path(model_path)
    resolved_moge = _resolve_moge_model_path(moge_model_name)
    dinov3_model_path = _resolve_dinov3_model_path()
    os.environ["PIXAL3D_BIREFNET_MODEL"] = _resolve_birefnet_model_path()
    os.environ["PIXAL3D_NAF_REPO"] = _resolve_naf_repo_path()

    unload_models()
    _configure_environment(attention_backend, sparse_conv_backend)
    _ensure_project_path()

    from pixal3d.pipelines import Pixal3DImageTo3DPipeline

    logger.info("Loading Pixal3D pipeline from %s", resolved_model_path)
    pipeline = Pixal3DImageTo3DPipeline.from_pretrained(resolved_model_path)

    logger.info("Building Pixal3D image condition models")
    for config in IMAGE_COND_CONFIGS.values():
        config["model_name"] = dinov3_model_path
    pipeline.image_cond_model_ss = _build_image_cond_model(IMAGE_COND_CONFIGS["ss"])
    pipeline.image_cond_model_shape_512 = _build_image_cond_model(IMAGE_COND_CONFIGS["shape_512"])
    pipeline.image_cond_model_shape_1024 = _build_image_cond_model(IMAGE_COND_CONFIGS["shape_1024"])
    pipeline.image_cond_model_tex_1024 = _build_image_cond_model(IMAGE_COND_CONFIGS["tex_1024"])

    pipeline.low_vram = bool(low_vram)
    pipeline.to(torch.device(device))
    _move_image_cond_models(pipeline, device, bool(low_vram))

    logger.info("Preloading Pixal3D NAF upsamplers")
    for attr in (
        "image_cond_model_ss",
        "image_cond_model_shape_512",
        "image_cond_model_shape_1024",
        "image_cond_model_tex_1024",
    ):
        model = getattr(pipeline, attr, None)
        if model is not None and getattr(model, "use_naf_upsample", False):
            if low_vram:
                model.to(device)
            model._load_naf()
            if low_vram:
                model.cpu()

    logger.info("Loading MoGe model from %s", resolved_moge)
    moge_model = _load_moge_model(device=device, model_name=resolved_moge)

    return Pixal3DBundle(pipeline=pipeline, moge_model=moge_model, device=device)


def compute_f_pixels(camera_angle_x: float, resolution: int) -> float:
    import torch

    focal_length = 16.0 / torch.tan(torch.tensor(camera_angle_x / 2.0))
    f_pixels = focal_length * resolution / 32.0
    return float(f_pixels.item())


def distance_from_fov(
    camera_angle_x: float,
    grid_point: torch.Tensor,
    target_point: torch.Tensor,
    mesh_scale: float,
    image_resolution: int,
) -> Dict[str, float]:
    import torch

    rotation_matrix = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    )
    gp = grid_point.to(torch.float32) @ rotation_matrix.T
    gp = gp / mesh_scale / 2
    xw, yw = gp[0].item(), gp[1].item()
    xt = float(target_point[0].item())
    f_pixels = compute_f_pixels(camera_angle_x, image_resolution)
    x_ndc = xt - image_resolution / 2.0
    distance_x = f_pixels * xw / x_ndc - yw
    return {"distance_from_x": float(distance_x), "f_pixels": float(f_pixels)}


def estimate_camera_params(
    image: Image.Image,
    moge_model: Any,
    device: str,
    mesh_scale: float,
    extend_pixel: int,
    image_resolution: int,
) -> Dict[str, float]:
    import numpy as np
    import torch

    pil_image = image.convert("RGB")
    width, _height = pil_image.size
    image_np = np.array(pil_image).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).to(device)
    with torch.no_grad():
        output = moge_model.infer(image_tensor)
    intrinsics = output["intrinsics"].squeeze().detach().cpu().numpy()
    fx_normalized = intrinsics[0, 0]
    fx = fx_normalized * width
    camera_angle_x = 2 * math.atan(width / (2 * fx))

    distance = distance_from_fov(
        camera_angle_x,
        torch.tensor([-1.0, 0.0, 0.0]),
        torch.tensor([0 - extend_pixel, image_resolution - 1 + extend_pixel]),
        mesh_scale,
        image_resolution,
    )["distance_from_x"]
    return {
        "camera_angle_x": float(camera_angle_x),
        "distance": float(distance),
        "mesh_scale": float(mesh_scale),
    }


def comfy_image_to_pil(image: torch.Tensor, mask: Optional[torch.Tensor] = None, index: int = 0) -> Image.Image:
    import numpy as np
    from PIL import Image

    img = image[index].detach().cpu().numpy()
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(img).convert("RGB")

    if mask is None:
        return pil

    mask_np = mask[index].detach().cpu().numpy()
    alpha = ((1.0 - mask_np) * 255.0).clip(0, 255).astype(np.uint8)
    rgba = pil.convert("RGBA")
    rgba.putalpha(Image.fromarray(alpha))
    return rgba


@contextmanager
def comfy_tqdm_progress(total: int) -> Iterator[None]:
    import comfy.utils

    pbar = comfy.utils.ProgressBar(max(1, int(total)))
    current = [0]

    def update(amount: int = 1) -> None:
        current[0] = min(current[0] + amount, max(1, int(total)))
        pbar.update_absolute(current[0], max(1, int(total)))

    class ProgressTqdm:
        def __init__(self, iterable=None, *args, **kwargs):
            self.iterable = iterable
            self.disable = kwargs.get("disable", False)

        def __iter__(self):
            for item in self.iterable:
                yield item
                if not self.disable:
                    update(1)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def update(self, n=1):
            if not self.disable:
                update(n)

        def close(self):
            return None

        def set_description(self, *args, **kwargs):
            return None

        def set_postfix(self, *args, **kwargs):
            return None

    flow_euler = None
    original = None
    try:
        from pixal3d.pipelines.samplers import flow_euler as flow_euler_module

        flow_euler = flow_euler_module
        original = flow_euler.tqdm
        flow_euler.tqdm = ProgressTqdm
        yield
    finally:
        if flow_euler is not None and original is not None:
            flow_euler.tqdm = original


def run_image_to_3d(
    bundle: Pixal3DBundle,
    image: Image.Image,
    seed: int,
    resolution: int,
    ss_guidance_strength: float,
    ss_guidance_rescale: float,
    ss_sampling_steps: int,
    ss_rescale_t: float,
    shape_slat_guidance_strength: float,
    shape_slat_guidance_rescale: float,
    shape_slat_sampling_steps: int,
    shape_slat_rescale_t: float,
    tex_slat_guidance_strength: float,
    tex_slat_guidance_rescale: float,
    tex_slat_sampling_steps: int,
    tex_slat_rescale_t: float,
    mesh_scale: float,
    extend_pixel: int,
    image_resolution: int,
    max_num_tokens: int,
) -> Pixal3DAsset:
    pipeline = bundle.pipeline
    torch.manual_seed(int(seed))

    image_preprocessed = pipeline.preprocess_image(image)
    camera_params = estimate_camera_params(
        image_preprocessed,
        bundle.moge_model,
        bundle.device,
        mesh_scale,
        extend_pixel,
        image_resolution,
    )

    ss_sampler = {
        "steps": int(ss_sampling_steps),
        "guidance_strength": float(ss_guidance_strength),
        "guidance_rescale": float(ss_guidance_rescale),
        "rescale_t": float(ss_rescale_t),
    }
    shape_sampler = {
        "steps": int(shape_slat_sampling_steps),
        "guidance_strength": float(shape_slat_guidance_strength),
        "guidance_rescale": float(shape_slat_guidance_rescale),
        "rescale_t": float(shape_slat_rescale_t),
    }
    tex_sampler = {
        "steps": int(tex_slat_sampling_steps),
        "guidance_strength": float(tex_slat_guidance_strength),
        "guidance_rescale": float(tex_slat_guidance_rescale),
        "rescale_t": float(tex_slat_rescale_t),
    }

    pipeline_type = f"{int(resolution)}_cascade"
    total = int(ss_sampling_steps) + int(shape_slat_sampling_steps) * 2 + int(tex_slat_sampling_steps)
    with comfy_tqdm_progress(total):
        mesh_list = pipeline.run(
            image_preprocessed,
            camera_params=camera_params,
            seed=int(seed),
            sparse_structure_sampler_params=ss_sampler,
            shape_slat_sampler_params=shape_sampler,
            tex_slat_sampler_params=tex_sampler,
            preprocess_image=False,
            return_latent=False,
            pipeline_type=pipeline_type,
            max_num_tokens=int(max_num_tokens),
        )

    mesh = mesh_list[0]
    return Pixal3DAsset(
        mesh=mesh,
        pipeline=pipeline,
        resolution=int(resolution),
        camera_params=camera_params,
    )


def export_asset_to_glb(
    asset: Pixal3DAsset,
    output_path: str,
    decimation_target: int,
    texture_size: int,
    remesh: bool,
) -> str:
    import numpy as np
    import o_voxel

    mesh = asset.mesh
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=asset.pipeline.pbr_attr_layout,
        grid_size=asset.resolution,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=int(decimation_target),
        texture_size=int(texture_size),
        remesh=bool(remesh),
        remesh_band=1,
        remesh_project=0,
        use_tqdm=True,
    )
    rot = np.array(
        [
            [-1, 0, 0, 0],
            [0, 0, -1, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )
    glb.apply_transform(rot)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    glb.export(output_path, extension_webp=True)
    return output_path


def unique_temp_png_path() -> str:
    import folder_paths

    temp_dir = folder_paths.get_temp_directory()
    os.makedirs(temp_dir, exist_ok=True)
    return os.path.join(temp_dir, f"pixal3d_{int(time.time() * 1000)}.png")
