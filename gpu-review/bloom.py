import pathlib
import statistics
import subprocess
import sys

import moderngl as m
import numpy as np

root = pathlib.Path(sys.argv[1])
smooth = "--smooth" in sys.argv
print("Bloom smoothing", smooth)
ctx = m.create_standalone_context()
print(ctx.info["GL_RENDERER"])


def source(i, old):
    p = f"shaders/program/composite{i}.glsl"
    return (
        subprocess.check_output(
            ["git", "-C", root, "show", "81f5a909e26fbf9e34f89bbfd93fa336d5a29f50:" + p]
        ).decode()
        if old
        else (root / p).read_text()
    )


def prog(i, old, smooth=False):
    s = source(i, old)
    if i == 4:
        code = s[s.index("float weight[") : s.index("//Includes//")].replace(
            '#include "/lib/misc/reprojection.glsl"', ""
        )
        code += s[
            s.index("void main()") : s.index(
                "#if MOTION_BLUR_EFFECT", s.index("void main()")
            )
        ]
        code += "outColor=vec4(blur,1.);}"
    else:
        code = s[
            s.index("    vec2 rescale") : s.index(
                "//Includes//", s.index("    vec2 rescale")
            )
        ]
        code = (
            "#if BLOOM_ENABLED == 1\n"
            + code
            + "\nvoid main(){vec3 color=vec3(0.);DoBloom(color,gl_FragCoord.xy/vec2(viewWidth,viewHeight),0.,0.);outColor=vec4(color,1.);}"
        )
    fs = (
        """#version 330
#define texture2D texture
#define BLOOM_ENABLED 1
#define OVERWORLD
#define BLOOM_STRENGTH 1.0
uniform float viewWidth,viewHeight;
uniform sampler2D colortex0,colortex3,colortex14,depthtex0;
uniform float frameTime;
uniform mat4 gbufferProjectionInverse,gbufferModelViewInverse,gbufferPreviousModelView,gbufferPreviousProjection;
uniform vec3 cameraPosition,previousCameraPosition;
#define max0(x) max(x,0.)
const float darknessFactor=0.;
out vec4 outColor;
"""
        + ("#define BLOOM_SMOOTHING\n" if smooth else "")
        + code
    )
    pr = ctx.program(
        vertex_shader="#version 330\nvoid main(){gl_Position=vec4(vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.,0.,1.);}",
        fragment_shader=fs,
    )
    return ctx.vertex_array(pr, [])


for w, h in [(1920, 1080), (2560, 1440), (3840, 2160), (1366, 768), (3440, 1440)]:
    size = (w, h)
    img = np.random.default_rng(3).random((h, w, 4), dtype=np.float32).astype("f2")
    img[: h // 2] = 0
    img[:, w // 2 : w // 2 + 5, 0] = 80
    img[::67, ::71, 1] = 100
    img[:4, :, 2] = 30
    src = ctx.texture(size, 4, img.tobytes(), dtype="f2")
    src.build_mipmaps()
    src.repeat_x = src.repeat_y = False
    src.use(0)

    def target(dtype, size=size):
        t = ctx.texture(size, 4, dtype=dtype)
        t.repeat_x = t.repeat_y = False
        return ctx.framebuffer([t])

    a, b = target("f2" if smooth else "f1"), target("f2")

    def render(pair, read=False, a=a, b=b, src=src, w=w, h=h):
        for idx, (v, f) in enumerate(zip(pair, [a, b])):
            f.use()
            if not idx:
                src.use(0)
                ctx.viewport = (0, 0, int(w * 0.4), int(h * 0.4))
            else:
                a.color_attachments[0].use(1)
            v.render(vertices=3)
        if read:
            return np.frombuffer(b.read(components=3, dtype="f2"), dtype="f2")

    pairs = [[prog(i, old, smooth) for i in (4, 5)] for old in (True, False)]
    for pair in pairs:
        for v in pair:
            p = v.program
            p["viewWidth"] = w
            p["viewHeight"] = h
            if not smooth:
                if "colortex3" in p:
                    p["colortex3"] = 1
            elif "frameTime" in p:
                p["frameTime"] = 0.016
                for name in [
                    "gbufferProjectionInverse",
                    "gbufferModelViewInverse",
                    "gbufferPreviousModelView",
                    "gbufferPreviousProjection",
                ]:
                    p[name].write(np.eye(4, dtype="f4").tobytes())
                p["previousCameraPosition"] = (0.01, 0.02, 0.0)
                p["colortex14"] = 2
                src.use(2)
            else:
                p["colortex14"] = 1
    a.clear()
    ref = render(pairs[0], True)
    a.clear()
    new = render(pairs[1], True)
    diff = np.abs(ref.astype("f4") - new)
    print(
        size,
        "max",
        diff.max(),
        "mean",
        diff.mean(),
        "changed",
        np.count_nonzero(diff),
        flush=True,
    )
    assert ref.max() > 0 and ref.std(dtype=np.float64) > 0 and diff.max() == 0
    if not smooth and w in (1920, 2560, 3840):
        times = [[], []]
        for k in range(100):
            for j in [k % 2, 1 - k % 2]:
                with ctx.query(time=True) as q:
                    for _ in range(24):
                        render(pairs[j])
                times[j].append(q.elapsed / 24e6)
        print(
            "median ms",
            *[round(statistics.median(t[6:]), 5) for t in times],
            flush=True,
        )
    for f in (a, b):
        f.color_attachments[0].release()
        f.release()
    src.release()
    for pair in pairs:
        for v in pair:
            v.program.release()
            v.release()
assert source(5, False).count("clamp(coord,") == 1 and "clamp(bloomCoord" not in source(
    5, False
)
assert "0.005 * scale" not in source(4, False)
