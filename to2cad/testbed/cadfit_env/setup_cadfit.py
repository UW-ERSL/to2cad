"""Install CADFit (github.com/ghadinehme/CADFit, CC BY-NC 4.0) in its own conda environment and run one test part.

    python to2cad\\testbed\\cadfit_env\\setup_cadfit.py D:\\abc        (stl2cad environment active, repository root)

Creates the conda environment `cadfit` (Python 3.10, CADFit's requirements.txt), ROOT/cadfit/CADFit (the source at a
fixed commit, its paths patched for Windows by patch_cadfit.py) and ROOT/cadfit/smoke (the test part). The running
environment is not changed. Safe to run again: finished steps are skipped or repeated without harm.
"""
import os
import shutil
import subprocess
import sys

COMMIT = "e225bbca0a27edab55794996eaaad777feb0a739"
KIT = os.path.dirname(os.path.abspath(__file__))


def run(*cmd, **kw):
    print(">", " ".join(cmd), flush=True)
    if subprocess.run(cmd, **kw).returncode:
        sys.exit("SETUP FAILED at: " + " ".join(cmd))


def main():
    root = os.path.abspath(sys.argv[1])
    src = os.path.join(root, "cadfit", "CADFit")
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        sys.exit("conda not found: run this from an Anaconda Prompt")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONNOUSERSITE"] = "1"
    if not os.path.exists(os.path.join(src, "run_pipeline.py")):
        run("git", "clone", "https://github.com/ghadinehme/CADFit.git", src)
        run("git", "-C", src, "checkout", "-q", COMMIT)
    inside = [conda, "run", "-n", "cadfit", "--no-capture-output", "python"]
    # the interpreter must be the environment's own: with no python in it, conda run finds another one on PATH
    check = lambda: subprocess.run(inside + [os.path.join(KIT, "patch_cadfit.py"), "--check-python"], env=env, capture_output=True).returncode
    envs = subprocess.run([conda, "env", "list"], env=env, capture_output=True, text=True).stdout
    if not any(line.split()[:1] == ["cadfit"] for line in envs.splitlines()):
        run(conda, "create", "-y", "-n", "cadfit", "--override-channels", "-c", "conda-forge", "python=3.10", "pip",
            env=env)
    elif check():                                              # made by hand without python, or with another one
        run(conda, "install", "-y", "-n", "cadfit", "--override-channels", "-c", "conda-forge", "python=3.10", "pip",
            env=env)
    if check():
        sys.exit("SETUP FAILED: the environment cadfit has no Python 3.10 of its own")
    run(*inside, "-m", "pip", "install", "-r", os.path.join(src, "requirements.txt"), env=env)
    run(*inside, os.path.join(KIT, "patch_cadfit.py"), src, env=env)
    print("running the test part (a few minutes)", flush=True)
    run(*inside, os.path.join(KIT, "smoke.py"), src, os.path.join(root, "cadfit", "smoke"), env=env)
    print("CADFit is installed: environment cadfit, source", src)


if __name__ == "__main__":
    main()
