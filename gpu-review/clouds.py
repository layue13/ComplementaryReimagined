"""Run with Python, numpy and moderngl. Pass a checkout containing baseline 81f5a90.
Offscreen Reimagined cloud comparison with synthetic uniforms and textures.
Timing columns: quality, altitude, sky fade, original ms, candidate ms.
"""

import pathlib
import statistics
import subprocess
import sys

import moderngl as m
import numpy as np

root = pathlib.Path(sys.argv[1])
ctx = m.create_standalone_context()
print(ctx.info["GL_RENDERER"])
lib = root / "shaders/lib"
clouds = lib / "atmospherics/clouds"
path = clouds / "reimaginedClouds.glsl"
old = (
    subprocess.check_output(
        [
            "git",
            "-C",
            root,
            "show",
            "81f5a909e26fbf9e34f89bbfd93fa336d5a29f50:"
            + path.relative_to(root).as_posix(),
        ]
    )
    .decode()
    .replace("\r", "")
)
new = path.read_text()


def function(src, name):
    a = src.index(name)
    return (
        src[a : src.index("\n    }", a) + 6]
        if name == "vec3 GetSky("
        else src[a : src.index("\n}", a) + 2]
    )


utils = (lib / "util/commonFunctions.glsl").read_text()
sky = function((lib / "atmospherics/sky.glsl").read_text(), "vec3 GetSky(")
main = (clouds / "mainClouds.glsl").read_text()
helpers = "\n".join(
    function(utils, n)
    for n in [
        "float sqrt1(",
        "float sqrt2(",
        "float sqrt3(",
        "float smoothstep1(",
        "float GetLuminance(",
    ]
)
helpers += function(
    (lib / "util/spaceConversion.glsl").read_text(), "vec3 ViewToPlayer("
)
helpers += function(main, "float InterleavedGradientNoiseForClouds(")
helpers += "\n" + (clouds / "cloudCoord.glsl").read_text()
helpers += "\n" + function(
    (lib / "util/spaceConversion.glsl").read_text(), "vec3 PlayerToShadow("
)
helpers += (
    "\n"
    + main[main.index("#if SHADOW_QUALITY") : main.index("#ifdef CLOUDS_REIMAGINED")]
)
helpers += "\n" + (lib / "atmospherics/fog/caveFactor.glsl").read_text()


def build(s, q, flags):
    fs = (
        """#version 330
#define texture2D texture
#define CLOUD_SPEED_MULT 100
#define RAIN_STYLE 1
#define clamp01(x) clamp(x,0.,1.)
#define max0(x) max(x,0.)
uniform sampler2D colortex3,gaux4;
uniform float syncedTime,shadowTime,nightFactor,sunVisibility,sunVisibility2,sunFactor,noonFactor,invNoonFactor,rainFactor,rainFactor2,invRainFactor,maxBlindnessDarkness,renderDistance,shadowDistance;
uniform int isEyeInWater,frameCounter;
uniform vec3 nightUpSkyColor,dayUpSkyColor,nightMiddleSkyColor,dayMiddleSkyColor,nightDownSkyColor,dayDownSkyColor,sunsetDownSkyColorP,waterFogColor,cloudLightColor,cloudAmbientColor,lightVec,sqrtAtmColorMult;
uniform mat4 gbufferModelViewInverse;
uniform ivec2 eyeBrightness;
uniform vec3 cam;
uniform float fade,depthLimit;
uniform int alt;
const float goldenRatio=.61803399;
in vec2 uv;
layout(location=0) out vec4 color;
layout(location=1) out float depth;
float pow2(float x){return x*x;}
#define shadow2D(t,p) vec4(texture(t,p))
#define projMAD(m,v) (vec3(m[0].x,m[1].y,m[2].z)*(v)+(m)[3].xyz)
#define cameraPosition cam
uniform float shadowMapBias,oceanAltitude,eyeBrightnessM;
uniform vec3 caveFogColor;
uniform mat4 shadowModelView,shadowProjection;
uniform sampler2DShadow shadowtex0;
"""
        + f"#define CLOUD_QUALITY {q}\n"
        + flags
        + "\n"
        + helpers
        + "\n"
        + sky
        + "\n"
        + s[s.index("const float cloudStretch") :]
        + """
void main(){
 vec3 dir=normalize(vec3(uv.x*2.-1.,uv.y*1.4-.7,1.));
 float jitter=fract(dot(gl_FragCoord.xy,vec2(.4521,.7623)));
 depth=.123;
 color=GetVolumetricClouds(alt,4000.,depth,fade,pow2(fade*3.333333-2.333333),cam,dir,depthLimit,dot(dir,normalize(lightVec)),dir.y,jitter);
#ifdef DOUBLE_REIM_CLOUDS
 if(color.a==0.) color=GetVolumetricClouds(alt+64,4000.,depth,fade,pow2(fade*3.333333-2.333333),cam,dir,depthLimit,dot(dir,normalize(lightVec)),dir.y,jitter);
#endif
}
"""
    )
    pr = ctx.program(
        vertex_shader="""#version 330
out vec2 uv;
void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);}""",
        fragment_shader=fs,
    )
    for k in pr:
        u = pr[k]
        if not isinstance(u, m.Uniform):
            continue
        if u.dimension == 16:
            u.write(
                (
                    np.diag([0.005, 0.005, 0.005, 1.0])
                    if k == "shadowProjection"
                    else np.eye(4)
                )
                .astype("f4")
                .tobytes()
            )
        elif u.dimension == 3:
            u.value = (0.28, 0.55, 0.93)
        elif u.dimension == 2:
            u.value = (100, 180)
        elif k not in ["colortex3", "gaux4"]:
            u.value = {
                "shadowtex0": 1,
                "oceanAltitude": 64.0,
                "renderDistance": 512.0,
                "shadowDistance": 160.0,
                "alt": 192,
                "syncedTime": 15.0,
                "sunVisibility": 0.8,
                "frameCounter": 15,
                "isEyeInWater": 0,
                "shadowTime": 0.95,
            }.get(k, 0.35)
    return ctx.vertex_array(pr, [])


def target(w, h):
    return ctx.framebuffer([ctx.texture((w, h), n, dtype="f4") for n in [4, 1]])


def setup(v, c, fade, limit):
    p = v.program
    p["cam"] = (142.1, c, -351.4)
    p["fade"] = fade
    p["depthLimit"] = limit


def draw(v):
    v.render(vertices=3)
    return [
        np.frombuffer(f.read(attachment=i, components=n, dtype="f4"), dtype="f4")
        for i, n in enumerate([4, 1])
    ]


tex = ctx.texture(
    (256, 256),
    4,
    np.random.default_rng(19).integers(0, 256, (256, 256, 4), dtype="u1").tobytes(),
)
tex.use()
shadow = ctx.depth_texture(
    (256, 256), np.random.default_rng(44).random((256, 256), dtype="f4").tobytes()
)
shadow.filter = (m.NEAREST, m.NEAREST)
shadow.use(1)
f = target(320, 180)
f.use()
cases = [
    (65, 1.0, 1e9),
    (192, 1.0, 1e9),
    (190, 0.7, 15.0),
    (196.2, 0.2, 500.0),
    (293, 0.9, 60.0),
    (65, 0.1, 1.0),
]
flags = [
    "#define DEFERRED1\n#define SHADOW_QUALITY -1",
    "#define DEFERRED1\n#define SHADOW_QUALITY 2\n#define CLOUD_CLOSED_AREA_CHECK\n#define TAA\n#define ATM_COLOR_MULTS",
    "#define SHADOW_QUALITY 2\n#define FIX_AMD_REFLECTION_CRASH",
]
flags.extend(
    [
        "#define DEFERRED1\n#define SHADOW_QUALITY 2\n#define TAA\n#define CLOUD_CLOSED_AREA_CHECK\n#define CAVE_FOG",
        "#define SHADOW_QUALITY 2\n#define VOXY_PATCH",
    ]
)
cases.extend([(188, 0.69999, 120.0), (197, 0.70001, 80.0), (192, 0.0, 0.0)])
flags.append(flags[1] + "\n#define DOUBLE_REIM_CLOUDS")
for q in (1, 2, 3):
    for fl in flags:
        vs = [build(s, q, fl) for s in (old, new)]
        for args in cases:
            for v in vs:
                setup(v, *args)
                for name, value in {
                    "isEyeInWater": int(args[0] == 188),
                    "nightFactor": float(args[0] == 197),
                    "sunVisibility": 0.0 if args[0] == 197 else 0.8,
                }.items():
                    if name in v.program:
                        v.program[name] = value
            a, b = map(draw, vs)
            for i in range(2):
                assert np.isfinite(a[i]).all() and np.array_equal(a[i], b[i]), (
                    q,
                    fl,
                    args,
                    i,
                    np.count_nonzero(a[i] != b[i]),
                    np.max(abs(a[i] - b[i])),
                )
            if args == cases[0]:
                assert np.any(a[1] != np.float32(0.123)) and np.any(
                    a[1] == np.float32(0.123)
                )
print(3 * len(flags) * len(cases), "color/alpha/depth comparisons passed")
loop = new.split("for (int i = 0; i < sampleCount; i++) {")[1].split("\n    }")[0]
assert "GetSky(" not in loop, "sky shading still runs inside divergent march"
f = target(1920, 1080)
f.use()
for q in [1, 2, 3]:
    vs = [build(s, q, flags[1]) for s in (old, new)]
    for args in [cases[0], cases[1], cases[4], cases[5]]:
        for v in vs:
            setup(v, *args)
        ts = [[], []]
        for k in range(60):
            for j in [k % 2, 1 - k % 2]:
                with ctx.query(time=True) as t:
                    for _ in range(3):
                        vs[j].render(vertices=3)
                ts[j].append(t.elapsed / 3e6)
        print(
            q,
            args[0],
            args[1],
            *[round(statistics.median(t[6:]), 5) for t in ts],
            flush=True,
        )
