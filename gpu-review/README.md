# Offscreen shader comparisons

These tests accompany the five GPU changes in [03f249d](https://github.com/layue13/ComplementaryReimagined/compare/81f5a90...03f249d). The test branch adds this directory to the candidate. The shader PR only changes GLSL.

## Reproduce

Use Python 3.12, Git and a desktop OpenGL context capable of GLSL 330 and timer queries. The recorded runs used Windows, an RTX 5060 Ti and NVIDIA 617.42. The Bloom case allocates 4K textures. Close other GPU workloads before benchmarking. Use a full clone so the baseline Git objects are available.

```sh
git clone --branch validation/gpu-03f249d https://github.com/layue13/ComplementaryReimagined.git
cd ComplementaryReimagined
python -m venv .venv
# Windows PowerShell
.venv/Scripts/python.exe -m pip install -r gpu-review/requirements.txt
.venv/Scripts/python.exe gpu-review/run.py .
```

On Linux use .venv/bin/python instead. With the standalone ZIP, extract it and pass the path of a separate checkout at 03f249d to run.py. The runner checks for a clean shaders directory. It reads the original files with git show at 81f5a909e26fbf9e34f89bbfd93fa336d5a29f50 and the candidate from disk. Do not use python -O. Run a single case with e.g. python gpu-review/bloom.py . --smooth from the test checkout.

## How to read the logs

Each run has 366 output comparisons. Readbacks must be finite and equal at the tested precision. A failure exits nonzero. Timer queries alternate the order of variants, discard warmup rounds and report median milliseconds per draw or Bloom draw pair. The scripts have no timing pass threshold. The three logs include all timing rows, including slower runs. Run 1 preceded formatting and explicit binding of loop-local Python variables. Runs 2 and 3 use the supplied files.

| Script | Compared output | Timing columns |
| --- | --- | --- |
| bloom.py | 5 sizes 脳 2 smoothing states. RGB after reconstruction, half-float readback. Synthetic bright lines, impulses and noise. Smoothing uses synthetic history and transforms. | Width and height precede each row. Original and candidate ms for unsmoothed 1080p, 1440p and 4K. |
| ssr.py | 2 tracing modes 脳 3 depth fields. Hit UV, distance and error at 1080p. Misses return zero. | Mode, field (0 continuous with sky, 1 random, 2 stepped), nonzero distances, original and candidate ms. |
| shafts.py | 40 Overworld and 8 End cases at 96脳64. RGBA entering the subsequent lighting stages. Counter checks that a fourth occluded shadow call is skipped. | Smoke flag, entity depth (1000000 means no occluder), original and candidate ms. |
| clouds.py | 3 quality settings 脳 6 macro sets 脳 9 camera and visibility inputs at 320脳180. RGBA and cloud depth, including the no-hit sentinel. | Quality, altitude, sky fade, original and candidate ms. |
| reflections.py | 7 scenes 脳 5 PBR/WSR combinations 脳 2 depth checks 脳 2 distance fades at 192脳108. Final synthetic composite color. | Scene, WSR mode (0 disabled), depth check, original, blur-only and combined ms. The middle column uses the new filter with the old composition. |

Except for Bloom, timings use 1920脳1080. The blur/gap counters measure shader-level requests in a separate instrumented run. Compilers and texture caches can change the number of physical reads. The rejection case deliberately perturbs the normal buffer relative to the center normal. The mixed case includes opaque, translucent, sky and Fresnel boundary inputs.

## Limits

The programs embed selected repository functions or blocks in standalone fragment shaders. They supply synthetic textures, matrices and uniform values. Unchanged helpers may be shared between variants. These comparisons do not compile entire Minecraft passes, exercise resource packs or reproduce real frame histories. Some checks depend on the exact spelling of the GLSL and may require maintenance after rebases. Absolute timings vary by driver, hardware and load. Never add independent pass timings to predict game FPS.
