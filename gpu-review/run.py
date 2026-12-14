"""Run all offscreen comparisons on a local Git checkout."""

import pathlib
import subprocess
import sys

if not __debug__:
    raise SystemExit("Assertions are required. Disable Python optimization.")
folder = pathlib.Path(__file__).resolve().parent
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()


def git(*args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


base = "81f5a909e26fbf9e34f89bbfd93fa336d5a29f50"
git("cat-file", "-e", base + "^{commit}")
print("Base", base, "candidate", git("rev-parse", "HEAD"), flush=True)
if git("status", "--porcelain", "--", "shaders"):
    raise SystemExit("Use a clean shaders directory.")
for test in ["bloom", "bloom --smooth", "ssr", "shafts", "clouds", "reflections"]:
    name, *args = test.split()
    print("Running", test, flush=True)
    subprocess.run(
        [sys.executable, "-u", folder / (name + ".py"), root, *args], check=True
    )
print("All six comparisons passed.")
