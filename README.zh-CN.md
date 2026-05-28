# ComfyUI_RH_Pixal3D

- [RunningHub 国内站](https://www.runninghub.cn/?inviteCode=rh-v1367)
- [RunningHub 国际站](https://www.runninghub.ai/?inviteCode=rh-v1367)

[English](README.md) | [简体中文](README_CN.md)

![License](https://img.shields.io/badge/License-Pixal3D%20Research-green)

这是 [TencentARC Pixal3D](https://huggingface.co/TencentARC/Pixal3D) 的 ComfyUI 节点插件。Pixal3D 是一个图像转 3D 流程，可以从单张图片生成带纹理的 GLB 资产。

## 功能

- 从 ComfyUI 本地模型目录加载 Pixal3D 图像转 3D 流程。
- 从输入图片和可选 mask 生成 3D 资产。
- 将带纹理的 `.glb` 文件保存到 ComfyUI 输出目录。
- 返回相机信息，供后续 3D 预览节点使用。
- 支持低显存模式，24 GB 显存建议开启。

## 安装

将本仓库克隆到 `ComfyUI/custom_nodes`：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/RH-RunningHub/ComfyUI_RH_Pixal3D.git
```

在 ComfyUI 使用的同一个 Python 环境中安装 Python 依赖：

```bash
cd ComfyUI/custom_nodes/ComfyUI_RH_Pixal3D
pip install -r requirements.txt
```

Pixal3D 还必须安装 `flex_gemm`、`o_voxel`、`nvdiffrast`、`nvdiffrec_render` 等 GPU 扩展 wheel，以及匹配的 NATTEN wheel。这些 wheel 和 Python、PyTorch、CUDA、GPU 架构强相关。已测试的 Torch 2.10.0 + CUDA 12.8 环境中，NATTEN 安装命令如下：

```bash
pip uninstall -y natten
pip install natten==0.21.6+torch2100cu128 -f https://whl.natten.org
python -c "import natten; print(natten.__version__, natten.HAS_LIBNATTEN)"
```

最后一条命令应该输出 `HAS_LIBNATTEN` 为 `True`。如果没有 libnatten，NAF 特征上采样会失败或退回到更慢的路径。

必装 CUDA 扩展源码仓库：

| 模块 | GitHub |
| --- | --- |
| `flash_attn` | [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) |
| `flex_gemm` | [JeffreyXiang/FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) |
| `o_voxel` | [microsoft/TRELLIS.2 o-voxel](https://github.com/microsoft/TRELLIS.2/tree/main/o-voxel) |
| `nvdiffrast` | [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast) |
| `nvdiffrec_render` | [NVlabs/nvdiffrec](https://github.com/NVlabs/nvdiffrec) |

请按照本 README 的说明，为 ComfyUI 当前使用的 Python、PyTorch、CUDA 和 GPU 架构安装或编译匹配版本。`requirements.txt` 中这些仓库地址只以注释形式保留，避免在不匹配环境里误触发源码编译。

## 模型下载与存放

节点执行时不会自动下载模型。运行工作流前，请先把所有必需模型放到 `ComfyUI/models` 下。

### 模型目录结构

```text
ComfyUI/
└── models/
    ├── Pixal3D/
    │   ├── pipeline.json
    │   └── ckpts/
    ├── MoGe/
    │   └── moge-2-vitl/
    │       └── model.pt
    ├── DINOv3/
    │   └── dinov3-vitl16-pretrain-lvd1689m/
    ├── BiRefNet/
    │   └── RMBG-2.0/
    └── NAF/
        ├── hubconf.py
        ├── src/
        └── naf_release.pth
```

### 使用 Hugging Face 下载

在 `ComfyUI` 目录下执行：

```bash
mkdir -p models/Pixal3D models/MoGe/moge-2-vitl models/DINOv3/dinov3-vitl16-pretrain-lvd1689m models/BiRefNet/RMBG-2.0 models/NAF
hf download TencentARC/Pixal3D --local-dir models/Pixal3D
hf download Ruicheng/moge-2-vitl --local-dir models/MoGe/moge-2-vitl
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir models/DINOv3/dinov3-vitl16-pretrain-lvd1689m
hf download briaai/RMBG-2.0 --local-dir models/BiRefNet/RMBG-2.0
git clone https://github.com/valeoai/NAF.git models/NAF
curl -L -o models/NAF/naf_release.pth https://github.com/valeoai/NAF/releases/download/model/naf_release.pth
```

`hf` 命令由 Hugging Face CLI 提供。

### 手动下载

| 组件 | 地址 | 存放目录 |
| --- | --- | --- |
| Pixal3D | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) | `ComfyUI/models/Pixal3D` |
| MoGe-2 ViT-L | [Ruicheng/moge-2-vitl](https://huggingface.co/Ruicheng/moge-2-vitl) | `ComfyUI/models/MoGe/moge-2-vitl` |
| DINOv3 ViT-L/16 | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | `ComfyUI/models/DINOv3/dinov3-vitl16-pretrain-lvd1689m` |
| RMBG-2.0 | [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) | `ComfyUI/models/BiRefNet/RMBG-2.0` |
| NAF 源码和权重 | [valeoai/NAF](https://github.com/valeoai/NAF) | `ComfyUI/models/NAF` |

### 模型配置建议

| GPU 显存 | 推荐设置 | 说明 |
| --- | --- | --- |
| 24 GB | `low_vram=true`，`resolution=1024` | 已测试路径。完整生成时模型加载显存压力较低。 |
| 48 GB 或更高 | `low_vram=false`，`resolution=1024` | 速度更快，更多模型会常驻 GPU。 |

## 使用

在 ComfyUI 中导入 API 工作流 [`examples/pixal3d_image_to_glb_api.json`](examples/pixal3d_image_to_glb_api.json)。

示例工作流引用 `pai.jpg` 作为输入图片。可以在 ComfyUI 中上传自己的图片，或者将 [`examples/pai.jpg`](examples/pai.jpg) 放到 `ComfyUI/input/pai.jpg` 后直接运行示例。

工作流包含：

1. `LoadImage`
2. `RunningHub Pixal3D Load Model`
3. `RunningHub Pixal3D Image to 3D`
4. `RunningHub Pixal3D Save GLB`

内置工作流使用 `low_vram=true`，并且 Pixal3D 三个阶段各使用 12 个采样步。这是面向 24 GB 显存的真实质量默认值。只做快速冒烟测试时，可以把三个采样步字段都调成 `1`。

## 节点说明

### RunningHub Pixal3D Load Model

加载 Pixal3D 及辅助模型。

- `attention_backend`：`flash_attn` 或 `flash_attn_3`。
- `sparse_conv_backend`：稀疏卷积后端，通常使用 `flex_gemm`。
- `low_vram`：执行时在 CPU/GPU 之间移动模型。24 GB 显存建议使用 `true`。

### RunningHub Pixal3D Image to 3D

执行 Pixal3D 生成。

- `resolution`：`1024` 或 `1536`。
- `ss_sampling_steps`、`shape_slat_sampling_steps`、`tex_slat_sampling_steps`：质量和速度控制参数。
- `camera_image_resolution`：相机估计使用的图像尺寸。
- `max_num_tokens`：高分辨率阶段的稀疏 token 上限。

### RunningHub Pixal3D Save GLB

将生成结果写出为 `.glb` 文件。

- `decimation_target`：目标网格面数。
- `texture_size`：纹理图集尺寸。
- `remesh`：导出前是否重新网格化。
- `filename_prefix`：`ComfyUI/output` 下的输出路径前缀。

## 许可证

本仓库 vendored 并适配了 Pixal3D 代码。Pixal3D 许可证包含在 [`LICENSE`](LICENSE) 中。该许可证限制 Pixal3D 仅用于学术目的，并声明 Pixal3D 不适用于欧盟境内使用。

其他依赖遵循各自许可证。

## 链接

- [RunningHub 国内站](https://www.runninghub.cn/?inviteCode=rh-v1367)
- [RunningHub 国际站](https://www.runninghub.ai/?inviteCode=rh-v1367)
- [Pixal3D 模型](https://huggingface.co/TencentARC/Pixal3D)
- [Pixal3D Demo](https://huggingface.co/spaces/TencentARC/Pixal3D)
- [MoGe](https://github.com/microsoft/MoGe)
- [NAF](https://github.com/valeoai/NAF)
- [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0)

## 致谢

此 ComfyUI 集成基于 [TencentARC Pixal3D](https://github.com/TencentARC/Pixal3D)。它还依赖 MoGe、DINOv3、RMBG/BiRefNet、NAF、TRELLIS.2 组件和相关 CUDA 扩展库。
