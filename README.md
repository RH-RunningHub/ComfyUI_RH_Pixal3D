# ComfyUI_RH_Pixal3D

ComfyUI wrapper for TencentARC Pixal3D image-to-3D generation.

## Nodes

- `RunningHub Pixal3D Load Model`
- `RunningHub Pixal3D Image to 3D`
- `RunningHub Pixal3D Save GLB`

Typical workflow:

```text
LoadImage -> RunningHub Pixal3D Image to 3D -> RunningHub Pixal3D Save GLB
                 ^
                 |
        RunningHub Pixal3D Load Model
```

The save node writes a `.glb` file under the ComfyUI output directory and returns a 3D preview UI payload.

## Model Path

The loader defaults to the Hugging Face repo:

```text
TencentARC/Pixal3D
```

You can also download the model manually and set `model_path` to a local folder containing `pipeline.json`, for example:

```text
ComfyUI/models/Pixal3D
```

## Dependencies

Pixal3D depends on the TRELLIS.2 stack plus MoGe, `o_voxel`, `utils3d`, `flex_gemm`, and an attention backend. The loader defaults to `flash_attn`, which matches environments with the standard `flash_attn` package installed; select `flash_attn_3` only when `flash_attn_interface` is installed. The small `requirements.txt` lists normal pip dependencies plus the pure Python `utils3d` wheel; GPU extension wheels are environment-specific.

For the upstream demo's pinned Python 3.10 / CUDA 12.4 environment, use `requirements-cu124-py310.txt` for the extension wheels and see `UPSTREAM_README.md` for the original installation notes.
