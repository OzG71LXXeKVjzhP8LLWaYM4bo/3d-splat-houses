"""Run gsplat's examples/simple_trainer.py, but seed the Gaussians from a 3DCT `init.npz`.

Usage (same CLI as simple_trainer.py):
    SPLAT_INIT_NPZ=/path/init.npz python gsplat_init.py mcmc --data_dir ... [flags]

simple_trainer only initialises from SfM points (positions + colours, knn scales). This wrapper
executes the trainer's module code, wraps `create_splats_with_optimizers` so that after the
normal init the parameter tensors are replaced with the 3DCT means / scales / rotations /
opacities / colours, then runs the trainer's own `__main__` block. Adam state is created lazily,
so swapping parameter data before the first step is safe.
"""

import os
import sys
import textwrap

TRAINER = os.environ.get("GSPLAT_TRAINER", "/opt/gsplat/examples/simple_trainer.py")
SH_C0 = 0.28209479177387814


def load_init(splats, path: str) -> None:
    import numpy as np
    import torch

    d = np.load(path)
    n = len(d["means"])
    dev = splats["means"].device

    def put(name: str, value) -> None:
        splats[name].data = torch.as_tensor(np.asarray(value), dtype=torch.float32, device=dev).contiguous()

    put("means", d["means"])
    put("scales", d["scales"])
    put("quats", d["quats"])
    put("opacities", d["opacities"])
    if "sh0" in splats:  # plain SH colours
        put("sh0", d["sh0"])
        k = splats["shN"].shape[1]
        shN = np.zeros((n, k, 3), dtype=np.float32)
        m = min(k, d["shN"].shape[1])
        shN[:, :m] = d["shN"][:, :m]
        put("shN", shN)
    else:  # --app_opt: colours are logit(rgb) plus a learned per-Gaussian feature
        rgb = np.clip(SH_C0 * d["sh0"][:, 0] + 0.5, 1e-4, 1 - 1e-4)
        put("colors", np.log(rgb / (1 - rgb)))
        put("features", np.random.default_rng(0).random((n, splats["features"].shape[1])))
    print(f"[gsplat_init] initialised {n:,} Gaussians from {path}", flush=True)


def main() -> None:
    source = open(TRAINER).read()
    marker = 'if __name__ == "__main__":'
    head, entry = source.split(marker, 1)
    sys.path.insert(0, os.path.dirname(TRAINER))
    namespace = {"__name__": "simple_trainer", "__file__": TRAINER}
    exec(compile(head, TRAINER, "exec"), namespace)

    original = namespace["create_splats_with_optimizers"]

    def create_with_init(*args, **kwargs):
        splats, optimizers = original(*args, **kwargs)
        path = os.environ.get("SPLAT_INIT_NPZ")
        if path:
            load_init(splats, path)
        return splats, optimizers

    namespace["create_splats_with_optimizers"] = create_with_init  # Runner looks it up at call time
    exec(compile(textwrap.dedent(entry), TRAINER, "exec"), namespace)


if __name__ == "__main__":
    main()
