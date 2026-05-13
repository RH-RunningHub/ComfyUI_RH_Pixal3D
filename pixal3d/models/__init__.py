import importlib

__attributes = {
    # Sparse Structure
    'SparseStructureEncoder': 'sparse_structure_vae',
    'SparseStructureDecoder': 'sparse_structure_vae',
    'SparseStructureFlowModel': 'sparse_structure_flow',
    
    # SLat Generation
    'SLatFlowModel': 'structured_latent_flow',
    'ElasticSLatFlowModel': 'structured_latent_flow',
    
    # SC-VAEs
    'SparseUnetVaeEncoder': 'sc_vaes.sparse_unet_vae',
    'SparseUnetVaeDecoder': 'sc_vaes.sparse_unet_vae',
    'FlexiDualGridVaeEncoder': 'sc_vaes.fdg_vae',
    'FlexiDualGridVaeDecoder': 'sc_vaes.fdg_vae'
}

__submodules = []

__all__ = list(__attributes.keys()) + __submodules

_DTYPE_MAP = {
    "F64": None,
    "F32": None,
    "F16": None,
    "BF16": None,
    "I64": None,
    "I32": None,
    "I16": None,
    "I8": None,
    "U8": None,
    "BOOL": None,
}


def _dtype_map():
    import torch

    _DTYPE_MAP.update({
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    })
    return _DTYPE_MAP


def _load_safetensors_local(path: str):
    import json
    import math
    import struct
    import torch

    dtype_map = _dtype_map()
    state_dict = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype_name = meta["dtype"]
            dtype = dtype_map.get(dtype_name)
            if dtype is None:
                # Pixal3D stores rope phase buffers as C64. These are derived
                # buffers and are safe to omit with strict=False.
                continue
            shape = tuple(meta["shape"])
            begin, end = meta["data_offsets"]
            f.seek(data_start + begin)
            raw = f.read(end - begin)
            tensor = torch.frombuffer(raw, dtype=dtype).clone()
            expected = math.prod(shape) if shape else 1
            if tensor.numel() != expected:
                raise ValueError(
                    f"Invalid tensor size for {key}: got {tensor.numel()}, expected {expected}"
                )
            state_dict[key] = tensor.reshape(shape)
    return state_dict

def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


def from_pretrained(path: str, **kwargs):
    """
    Load a model from a pretrained checkpoint.

    Args:
        path: The path to the checkpoint. Can be either local path or a Hugging Face model name.
              NOTE: config file and model file should take the name f'{path}.json' and f'{path}.safetensors' respectively.
        **kwargs: Additional arguments for the model constructor.
    """
    import os
    import json
    is_local = os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors")

    if is_local:
        config_file = f"{path}.json"
        model_file = f"{path}.safetensors"
    else:
        raise FileNotFoundError(
            f"Pixal3D model files not found: {path}.json / {path}.safetensors. "
            "Use local model files; automatic Hugging Face downloads are disabled."
        )

    with open(config_file, 'r') as f:
        config = json.load(f)
    model = __getattr__(config['name'])(**config['args'], **kwargs)
    state_dict = _load_safetensors_local(model_file)
    model.load_state_dict(state_dict, strict=False)

    return model


# For Pylance
if __name__ == '__main__':
    from .sparse_structure_vae import SparseStructureEncoder, SparseStructureDecoder
    from .sparse_structure_flow import SparseStructureFlowModel
    from .structured_latent_flow import SLatFlowModel, ElasticSLatFlowModel
        
    from .sc_vaes.sparse_unet_vae import SparseUnetVaeEncoder, SparseUnetVaeDecoder
    from .sc_vaes.fdg_vae import FlexiDualGridVaeEncoder, FlexiDualGridVaeDecoder
