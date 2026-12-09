import os
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REAL_TRAINER = Path(os.environ.get("GSPLAT_TRAINER_SRC", ""))

FAKE_TRAINER = '''
import sys
def create_splats_with_optimizers(parser, n=3):
    return {"means": [0] * n}, {}

class Runner:
    def __init__(self):
        self.splats, _ = create_splats_with_optimizers(None)

if __name__ == "__main__":
    """
    Usage docstring, indented like the real trainer.
    """
    r = Runner()
    print("ARGS", sys.argv[1:], "SPLATS", r.splats)
'''


def test_wrapper_patches_init_and_runs_main(tmp_path, monkeypatch):
    trainer = tmp_path / "simple_trainer.py"
    trainer.write_text(FAKE_TRAINER)
    # Replace load_init (needs torch) with a marker so the patch path is observable.
    shim = tmp_path / "run.py"
    shim.write_text(textwrap.dedent(f'''
        import sys
        sys.path.insert(0, {str(HERE)!r})
        import gsplat_init
        gsplat_init.load_init = lambda splats, path: splats.update(means="FROM_" + path)
        gsplat_init.main()
    '''))
    env = {**os.environ, "GSPLAT_TRAINER": str(trainer), "SPLAT_INIT_NPZ": "init.npz"}
    out = subprocess.run([sys.executable, str(shim), "mcmc", "--x", "1"], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert "ARGS ['mcmc', '--x', '1']" in out
    assert "FROM_init.npz" in out


def test_real_trainer_splits_and_compiles():
    if not REAL_TRAINER.is_file():
        import pytest
        pytest.skip("set GSPLAT_TRAINER_SRC to gsplat/examples/simple_trainer.py")
    src = REAL_TRAINER.read_text()
    assert src.count('if __name__ == "__main__":') == 1
    head, entry = src.split('if __name__ == "__main__":', 1)
    compile(head, "head", "exec")
    compile(textwrap.dedent(entry), "entry", "exec")
    assert "def create_splats_with_optimizers" in head
    assert "create_splats_with_optimizers(" in head.split("def create_splats_with_optimizers", 1)[1]
