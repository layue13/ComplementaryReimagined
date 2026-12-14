import pathlib
import statistics
import subprocess
import sys

import moderngl as m
import numpy as np

root = pathlib.Path(sys.argv[1])
ctx = m.create_standalone_context()
print(ctx.info["GL_RENDERER"])


def program(opt, old):
    path = "shaders/" + ("lib/materials/materialMethods/reflections.glsl")
    s = (
        subprocess.check_output(
            [
                "git",
                "-C",
                root,
                "show",
                "81f5a909e26fbf9e34f89bbfd93fa336d5a29f50:" + path,
            ]
        )
        .decode()
        .replace("\r", "")
        if old
        else (root / path).read_text()
    )
    fs = """#version 330
#define texture2D texture
uniform sampler2D depthtex;
uniform mat4 gbufferProjection,gbufferProjectionInverse;
const float near=0.05,far=256.,farMinusNear=far-near;
in vec2 texCoord;
out vec4 color;
vec2 pow2(vec2 x){return x*x;}
float noise(){return fract(dot(floor(gl_FragCoord.xy),vec2(.4521,.7623)));}
"""
    fs += f"#define WORLD_SPACE_REFLECTIONS_INTERNAL {opt}\n"
    fs += (
        s[s.index("vec3 nvec3") : s.index("}", s.index("vec3 nvec3")) + 1]
        + """
void main(){
 float dither=noise(),fresnel=.5;
 vec2 rEdge=vec2(.525);
 vec3 viewPos=nvec3(gbufferProjectionInverse*vec4(texCoord*2.-1.,texture(depthtex,texCoord).r*2.-1.,1.));
 float lViewPos=length(viewPos);
 vec3 normalMR=normalize(vec3(0.,1.,0.15*dither)),nViewPosR=reflect(normalize(viewPos),normalMR);
 vec4 reflection=vec4(0.);
 color=vec4(0.);
"""
    )
    fs += s[
        s.index("vec3 start =") : s.index(
            "            #ifdef COMPOSITE", s.index("float lViewPosRT =")
        )
    ]
    fs += (
        "bool possibleReflection=true;\n"
        + s[
            s.index("// Finalizing Terrain") : s.index(
                "vec2 edgeFactor = pow2(pow2(pow2(cdist)))"
            )
        ]
    )
    fs += "color=vec4(refPos.xy,dist,err);}}}"
    p = ctx.program(
        vertex_shader="""#version 330
out vec2 texCoord;
void main(){texCoord=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(texCoord*2.-1.,0.,1.);}""",
        fragment_shader=fs,
    )
    mat = np.array(
        [
            [1.0, 0, 0, 0],
            [0, 1.77778, 0, 0],
            [0, 0, -256.05 / 255.95, -25.6 / 255.95],
            [0, 0, -1, 0],
        ],
        dtype="f4",
    )
    for k, v in [
        ("gbufferProjection", mat),
        ("gbufferProjectionInverse", np.linalg.inv(mat)),
    ]:
        if k in p:
            p[k].write(v.T.copy().tobytes())
    return ctx.vertex_array(p, [])


w, h = 1920, 1080
y, x = np.mgrid[:h, :w]
for opt in [-1, 1]:
    vs = [program(opt, b) for b in [True, False]]
    f = ctx.simple_framebuffer((w, h), components=4, dtype="f4")
    f.use()
    for scene, z in enumerate(
        [
            np.where(y > 710, 1.0, 0.992 + 0.007 * y / h + 0.0008 * np.sin(x / 35)),
            0.97 + 0.029 * np.random.default_rng(1).random((h, w)),
            np.where(x % 300 < 120, 0.997, 0.985),
        ]
    ):
        t = ctx.texture((w, h), 1, z.astype("f4").tobytes(), dtype="f4")
        t.filter = (m.NEAREST, m.NEAREST)
        t.repeat_x = t.repeat_y = False
        t.use()

        def draw(v, f=f):
            v.render(vertices=3)
            return np.frombuffer(f.read(components=4, dtype="f4"), dtype="f4")

        t.use(0)
        a, b = map(draw, vs)
        assert np.count_nonzero(a[2::4]) > 0
        assert np.isfinite(a).all() and np.array_equal(a, b), (
            np.count_nonzero(a != b),
            np.max(abs(a - b)),
        )
        times = [[], []]
        for k in range(36):
            for j in (k % 2, 1 - k % 2):
                with ctx.query(time=True) as q:
                    for _ in range(4):
                        vs[j].render(vertices=3)
                times[j].append(q.elapsed / 4e6)
        print(
            "SSR",
            opt,
            scene,
            np.count_nonzero(a[2::4]),
            *[round(statistics.median(l[6:]), 5) for l in times],
            flush=True,
        )
        t.release()
    f.release()
assert (
    "dist = length(start - rfragpos);"
    not in (root / "shaders/lib/materials/materialMethods/reflections.glsl")
    .read_text()
    .split("for (int i = 0; i < sampleCount; i++)")[1]
    .split("float lViewPosRT")[0]
)
