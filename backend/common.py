"""Shared Modal objects: app, storage, job state and container images."""

import os
from pathlib import Path

import modal

APP_NAME = "splat-houses"
DATA_DIR = "/data"  # Modal Volume mount point
GSPLAT_DIR = "/opt/gsplat"
GSPLAT_REF = "v1.5.3"
MODELS_DIR = "/models"  # Hugging Face cache (DA3 weights)
DA3_REPO = "https://github.com/ByteDance-Seed/Depth-Anything-3.git"
DA3_REF = "main"  # TODO: pin a commit once a run is verified
CT3D_DIR = "/opt/ct3d"
CT3D_REPO = "https://github.com/stnamjef/3DConsistencyTokens.git"
CT3D_REF = "74301f5118813ab94976a2f640ddf338dd4d1de5"
GSPLAT_INIT_SCRIPT = "/opt/gsplat_init.py"
HERE = Path(__file__).parent
# GPU types; override with env vars, e.g. CT3D_GPU=H100 or DA3_GPU=A100-80GB.
CT3D_GPU = os.environ.get("CT3D_GPU", "L40S")  # 128 views peak at ~26 GB
DA3_GPU = os.environ.get("DA3_GPU", "H100")
BUILD_GPU = "L40S"  # only used to compile CUDA extensions while building images
# Source builds inside images (gsplat, 3DCT requirements) also go through uv.
UV_SYSTEM = "uv pip install --system --compile-bytecode"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("splat-data", create_if_missing=True)
jobs = modal.Dict.from_name("splat-jobs", create_if_missing=True)
models_volume = modal.Volume.from_name("splat-models", create_if_missing=True)

LOCAL_MODULES = ("common", "colmap_io", "ct3d", "ct3d_math", "da3", "frames", "pipeline")

# Lightweight image for the HTTP API.
web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("fastapi[standard]>=0.115", "python-multipart")
    .add_local_python_source(*LOCAL_MODULES)
)

# GPU image: CUDA toolchain (gsplat compiles CUDA kernels), COLMAP, ffmpeg,
# gsplat + its example trainer, and Node for @playcanvas/splat-transform.
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .env({"DEBIAN_FRONTEND": "noninteractive", "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0", "QT_QPA_PLATFORM": "offscreen"})
    .apt_install("git", "curl", "ffmpeg", "colmap", "build-essential", "ninja-build", "libgl1", "libglib2.0-0")
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -",
        "apt-get install -y nodejs",
        "npm install -g @playcanvas/splat-transform",
    )
    .uv_pip_install("torch==2.4.1", "torchvision==0.19.1", index_url="https://download.pytorch.org/whl/cu124")
    .uv_pip_install("numpy<2", "opencv-python-headless", "ninja", "setuptools", "wheel", "uv")
    .run_commands(
        f"git clone --recursive --branch {GSPLAT_REF} https://github.com/nerfstudio-project/gsplat.git {GSPLAT_DIR}",
        f"cd {GSPLAT_DIR} && {UV_SYSTEM} --no-build-isolation .",
        f"cd {GSPLAT_DIR}/examples && {UV_SYSTEM} --no-build-isolation -r requirements.txt",
        gpu=BUILD_GPU,  # build CUDA extensions with a GPU present
    )
    .add_local_file(HERE / "gsplat_init.py", GSPLAT_INIT_SCRIPT)
    .add_local_python_source(*LOCAL_MODULES)
)

# Depth Anything 3 image (separate from gpu_image to keep torch/xformers versions independent).
da3_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .uv_pip_install("torch==2.5.1", "torchvision==0.20.1", "xformers==0.0.28.post3",
                    index_url="https://download.pytorch.org/whl/cu124")
    .uv_pip_install(f"git+{DA3_REPO}@{DA3_REF}")
    .env({"HF_HOME": MODELS_DIR})
    .add_local_python_source(*LOCAL_MODULES)
)

# 3D Consistency Tokens (research use; weights have no stated licence). Its stack needs
# torch 2.9 + CUDA 13.0 and a prebuilt flash-attn wheel. The repo targets Python 3.10, but Modal >= 1.7
# requires 3.11+, so we swap its cp310 flash-attn wheel for the cp311 build of the same release.
ct3d_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu22.04", add_python="3.11")
    .env({"DEBIAN_FRONTEND": "noninteractive", "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",
          "HF_HOME": MODELS_DIR})
    .apt_install("git", "build-essential", "ninja-build", "libgl1", "libglib2.0-0")
    .uv_pip_install("torch==2.9.0", "torchvision==0.24.0", "xformers==0.0.33.post1",
                    index_url="https://download.pytorch.org/whl/cu130")
    .uv_pip_install("setuptools", "wheel", "uv")
    .run_commands(
        f"git clone {CT3D_REPO} {CT3D_DIR} && cd {CT3D_DIR} && git checkout {CT3D_REF}"
        " && git submodule update --init --recursive",
        f"cd {CT3D_DIR} && sed -i 's/-cp310-cp310-/-cp311-cp311-/' requirements.txt"
        f" && {UV_SYSTEM} -r requirements.txt",
        # gsplat compiles its CUDA kernels on first import; do it at build time
        'python -c "import torch, gsplat; from gsplat.cuda._backend import _C"',
        gpu=BUILD_GPU,
    )
    .add_local_python_source(*LOCAL_MODULES)
)
