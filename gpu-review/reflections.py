"""Python + numpy + moderngl. Pass a checkout containing 81f5a90.
Compare the actual reflection block against the pre-change revision.
Timing: milliseconds at 1080p, original, blur-only, both. Synthetic textures.
"""

import pathlib
import statistics
import subprocess
import sys

import moderngl as m
import numpy as np

root = pathlib.Path(sys.argv[1])
base = "81f5a909e26fbf9e34f89bbfd93fa336d5a29f50"
ctx = m.create_standalone_context()
print(ctx.info["GL_RENDERER"])


def read(path, old):
    path = "shaders/" + path
    if old:
        return (
            subprocess.check_output(["git", "-C", root, "show", base + ":" + path])
            .decode()
            .replace("\r", "")
        )
    return (root / path).read_text()


def build(old, mode, check, count=False, pbr=True, res=0.5, lod=False, blur_only=False):
    c = read("program/composite1.glsl", old)
    b = read("lib/materials/materialMethods/reflectionBlurFilter.glsl", old)
    if blur_only:
        c = read("program/composite1.glsl", True).replace(
            "sampleBlurFilteredReflection(compositeReflection, ",
            "sampleBlurFilteredReflection(texture2D(colortex4, texCoord).rgb, ",
        )
    block = c[
        c.index("    #if defined PBR_REFLECTIONS", c.index("void main()")) : c.index(
            "    vec4 screenPos1"
        )
    ]
    depth = c[c.index("float GetLinearDepth") : c.index("//Includes//")]
    fs = (
        """#version 130
#define WATER_REFLECT_QUALITY 2
#define SMOOTHNESS_AFFECTED_REF_BLUR
uniform sampler2D colortex1,colortex4,colortex6,colortex7,colortex8,depthtex0,depthtex1;
uniform vec2 view;
uniform mat4 gbufferModelView;
uniform float near,far;
in vec2 texCoord;
out vec4 result;
#define texelCoord ivec2(gl_FragCoord.xy)
float pow2(float x){return x*x;}
vec2 visits=vec2(0.);
"""
        + f"#define WORLD_SPACE_REF_MODE {mode}\n#define WORLD_SPACE_REFLECTIONS_INTERNAL {1 if mode else -1}\n#define REFLECTION_RES {res}\n"
    )
    if check:
        fs += "#define REFLECTION_BLUR_DEPTH_CHECK\n"
    if pbr:
        fs += "#define PBR_REFLECTIONS\n"
    if lod:
        fs += "#define DISTANT_HORIZONS\n"
    if count:
        for idx, name in enumerate(("blur", "gap")):
            fs += f"vec4 {name}(sampler2D t,vec2 p){{visits[{idx}]+=1.;return texture(t,p);}}\nvec4 {name}(sampler2D t,vec2 p,float z){{visits[{idx}]+=1.;return textureLod(t,p,z);}}\n"
        for op in ["texture2D", "texture2DLod"]:
            b = b.replace(op + "(colortex7,", "blur(colortex7,")
            block = block.replace(op + "(colortex7,", "gap(colortex7,")
    fs += (
        depth
        + b
        + """
void main(){
 vec3 color=vec3(.2,.5,.8);
 float z0=texelFetch(depthtex0,texelCoord,0).r;
 float z1=texelFetch(depthtex1,texelCoord,0).r;
 vec3 nViewPos=normalize(vec3(texCoord*2.-1.,-1.));
 float lViewPos=texCoord.x*far;
 float dither=fract(dot(gl_FragCoord.xy,vec2(.4521,.7623)));
 vec2 texCoordM=texCoord+vec2(.001);
"""
        + block
        + ("result=vec4(visits,0.,1.);}" if count else "result=vec4(color,1.);}")
    )
    pr = ctx.program(
        vertex_shader="""#version 130
out vec2 texCoord;
void main(){texCoord=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(texCoord*2.-1.,0.,1.);}""",
        fragment_shader=fs,
    )
    for k, v in {
        "colortex1": 0,
        "colortex4": 1,
        "colortex6": 2,
        "colortex7": 3,
        "colortex8": 4,
        "depthtex0": 5,
        "depthtex1": 6,
        "near": 0.05,
        "far": 256.0,
        "view": size,
    }.items():
        if k in pr:
            pr[k] = v
    if "gbufferModelView" in pr:
        pr["gbufferModelView"].write(np.eye(4, dtype="f4").tobytes())
    return ctx.vertex_array(pr, [])


def scene(kind):
    w, h = size
    y, x = np.indices((h, w), dtype=np.int32)
    normal = np.zeros((h, w, 4), dtype="f2")
    normal[:, :, 2] = 1.0
    if kind in ["edges", "mixed", "reject"]:
        normal[:, :, 0] = ((x // (2 if kind == "reject" else 18) + y // 12) % 2) * 0.8
    normal[:, :, 3] = 0.55
    z = np.full((h, w), 0.995, "f4")
    if kind in ["depth", "mixed"]:
        z[:, ::2] = 0.9999
    z1 = z.copy()
    if kind == "glass":
        z1[:] = 0.999
    if kind == "mixed":
        z1[x % 71 < 25] = 0.999
        z[y % 23 == 0] = 0.55
        z[y % 23 == 1] = 1.0
        normal[y % 23 == 2, 3] = 0.0
        normal[y % 23 == 3, 3] = 1.0
    if kind == "off":
        normal[:, :, 3] = 0.0
    rng = np.random.default_rng(11)

    def bind(i, a):
        t = ctx.texture(
            size,
            1 if a.ndim == 2 else 4,
            a.tobytes(),
            dtype="f4" if a.ndim == 2 else "f2",
            internal_format={0: 0x8F96, 1: 0x8F97, 2: 0x8051}.get(i),
        )
        t.repeat_x = t.repeat_y = False
        t.filter = (m.NEAREST, m.NEAREST) if i in (0, 1, 5, 6) else (m.LINEAR, m.LINEAR)
        t.use(i)
        textures.append(t)

    textures = []
    other = normal.copy()
    if kind == "reject":
        other[:, :, 1] = 0.06
    bind(0, other)
    bind(1, normal)
    for i in (2, 3, 4):
        a = rng.random((h, w, 4), dtype="f4").astype("f2")
        if i == 4:
            a[:, ::3, 3] = 1.0
        bind(i, a)
    bind(5, z)
    bind(6, z1)
    return textures


def draw(v):
    v.render(vertices=3)
    return np.frombuffer(f.read(components=4, dtype="f4"), dtype="f4").reshape(-1, 4)


def pair(*args, **kwargs):
    return [build(old, *args, **kwargs) for old in (True, False)]


size = (192, 108)
f = ctx.simple_framebuffer(size, components=4, dtype="f4")
f.use()
fail = []
cases = 0
for kind in ["flat", "edges", "reject", "depth", "glass", "mixed", "off"]:
    textures = scene(kind)
    for mode, pbr, res in [
        (0, True, 0.5),
        (1, True, 0.5),
        (1, True, 1.0),
        (2, True, 0.5),
        (1, False, 0.5),
    ]:
        for check in (False, True):
            for lod in (False, True):
                a, b = map(draw, pair(mode, check, pbr=pbr, res=res, lod=lod))
                assert np.isfinite(a).all() and np.array_equal(a, b), (
                    kind,
                    mode,
                    check,
                    lod,
                    np.max(abs(a - b)),
                )
                cases += 1
    a, b = map(draw, pair(1, True, count=True))
    print(kind, "blur/gap", a[:, :2].mean(0), b[:, :2].mean(0))
    if kind in ("edges", "depth") and not b[:, 0].sum() < a[:, 0].sum():
        fail.append(kind + " wasted blur reads")
    if kind in ("flat", "off") and b[:, 1].any():
        fail.append(kind + " wasted gap reads")
    if kind == "glass":
        assert (b[:, 1] == 5).all()
    for t in textures:
        t.release()
print(cases, "pixel comparisons passed")
assert not fail, fail
size = (1920, 1080)
f = ctx.simple_framebuffer(size, components=4, dtype="f2")
f.use()
for kind in ["mixed", "glass", "flat", "edges", "depth", "reject"]:
    textures = scene(kind)
    for mode, check in [(0, False), (1, True), (2, False), (0, True)]:
        if kind == "glass" and not mode:
            continue
        vs = pair(mode, check)
        vs.insert(1, build(False, mode, check, blur_only=True))
        ts = [[], [], []]
        for k in range(30):
            for j in [k % 3, (k + 1) % 3, (k + 2) % 3]:
                with ctx.query(time=True) as t:
                    for _ in range(2):
                        vs[j].render(vertices=3)
                ts[j].append(t.elapsed / 2e6)
        print(
            kind,
            mode,
            "depth-check" if check else "no-depth-check",
            *[round(statistics.median(t[6:]), 5) for t in ts],
            flush=True,
        )
    for t in textures:
        t.release()
