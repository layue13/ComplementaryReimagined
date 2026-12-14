import pathlib
import statistics
import subprocess
import sys

import moderngl as m
import numpy as np

root = pathlib.Path(sys.argv[1])
ctx = m.create_standalone_context()
print(ctx.info["GL_RENDERER"])
path = "shaders/lib/atmospherics/volumetricLight/volumetricLight.glsl"
old = (
    subprocess.check_output(
        ["git", "-C", root, "show", "81f5a909e26fbf9e34f89bbfd93fa336d5a29f50:" + path]
    )
    .decode()
    .replace("\r", "")
)
new = (root / path).read_text()


def part(file, a, b):
    s = (root / "shaders/lib" / file).read_text()
    return s[s.index(a) : s.index(b, s.index(a))]


shadow = part(
    "util/spaceConversion.glsl", "vec3 PlayerToShadow", "vec3 ShadowClip"
) + part("lighting/shadowSampling.glsl", "vec3 GetShadowPos", "#ifndef COMPOSITE1")
noise = part("util/commonFunctions.glsl", "float Noise3D", "float GetSkyLightFactor")


def build(src, count, detail, smoke, q, end=False):
    body = src[
        src.index("    #endif", src.index("float smokePower"))
        + len("    #endif") : src.index(
            "// ============================== End of Step 3"
        )
    ]
    fs = (
        """#version 330
#define texture2DLod textureLod
#define OVERWORLD
#define COMPOSITE1
#define ENTITY_LIGHT_SHAFT_BLENDING
#define texture2D texture
#define shadow2D(t,p) vec4(texture(t,p))
#define projMAD(m,v) (vec3(m[0].x,m[1].y,m[2].z)*(v)+(m)[3].xyz)
#define clamp01(x) clamp(x,0.,1.)
uniform sampler2D shadowtex0,shadowcolor1,noisetex;
uniform sampler2DShadow shadowtex1;
uniform mat4 shadowProjection,shadowModelView,gbufferModelViewInverse;
uniform float shadowMapBias,entityLinearDepthM,lViewPos0,rayEnd,maxDistance,qualityThreshold,frameTimeCounter;
uniform int nearSamples,isEyeInWater;
uniform vec3 cameraPosition,translucentMult;
uniform int fixedSample;
in vec2 uv;
out vec4 result;
float smoothstep1(float x){return x*x*(3.-2.*x);}
vec3 pow2(vec3 x){return x*x;}
float visits=0.;
"""
        + f"#define DETAIL_QUALITY {detail}\n#define SHADOW_QUALITY {q}\n"
        + ("#define LIGHTSHAFT_SMOKE\n" if smoke else "")
        + noise
        + shadow.replace(
            "vec3 shadowPos = PlayerToShadow",
            ("visits+=1.;" if count else "") + "vec3 shadowPos = PlayerToShadow",
        )
        + """
void main(){
 vec3 rayDirection=normalize(vec3(uv*2.-1.,-1.));
 vec2 shadowMapResolutionM=vec2(textureSize(shadowtex0,0));
 vec3 vlColorReducer=vec3(.4);
 float oceanAltitude=64.,sunVisibility=.9,eyeBrightnessM=.7,smokePower=.5;
 int farSamples=1;
 float sampleDistribution=2.,sampleDistributionFar=2.5,fogCurve=.9,lastDistance=0.;
 float dither=fixedSample==1?0.:fract(dot(gl_FragCoord.xy,vec2(.4521,.7623)));
 vec4 volumetricLight=vec4(0.);
"""
        + body
        + ("result=vec4(visits);" if count else "result=volumetricLight;")
        + "}"
    )
    if end:
        beam = part(
            "atmospherics/volumetricLight/enderBeams.glsl",
            "vec2 wind =",
            "#endif //INCLUDE_ENDER_BEAMS",
        )
        fs = (
            fs.replace(
                "#define OVERWORLD",
                "#define END\n#define END_BEAM_HEIGHT 1.0\n#define END_BEAM_CENTER_ALT 68\n#define END_BEAM_INTENSITY 1.0",
            )
            .replace(
                "void main(){",
                "const vec3 ambientColor=vec3(.2,.3,.6),endOrangeCol=vec3(.6,.2,.1);float pow2(float x){return x*x;}\n"
                + beam
                + "\nvoid main(){float vlFactor=.4,beamScale=1.;vec3 nViewPos=vec3(0.,0.,-1.);",
            )
            .replace("int farSamples=1;", "int farSamples=15;")
            .replace("sampleDistribution=2.", "sampleDistribution=1.3")
            .replace("fogCurve=.9", "fogCurve=.55")
        )
    pr = ctx.program(
        vertex_shader="""#version 330
out vec2 uv;
void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);}""",
        fragment_shader=fs,
    )
    for k, v in {
        "shadowtex1": 1,
        "shadowMapBias": 0.7,
        "nearSamples": 8 if count else 10,
        "maxDistance": 256.0,
        "qualityThreshold": 128.0,
        "translucentMult": (0.5, 0.6, 0.7),
        "cameraPosition": (0.0, 63.0, 0.0),
    }.items():
        if k in pr:
            pr[k] = v
    for k in ["shadowProjection", "shadowModelView", "gbufferModelViewInverse"]:
        if k in pr:
            pr[k].write(
                np.diag(
                    [0.006, 0.006, 0.006, 1.0] if k == "shadowProjection" else [1.0] * 4
                )
                .astype("f4")
                .tobytes()
            )
    return ctx.vertex_array(pr, [])


data = np.random.default_rng(3).random((1024, 1024), dtype="f4").tobytes()
tex = ctx.texture((1024, 1024), 1, data, dtype="f4")
tex.use(0)
d = ctx.depth_texture((1024, 1024), data)
d.use(1)


def setup(v, e, z, r, fix):
    for k, x in {
        "entityLinearDepthM": e,
        "lViewPos0": z,
        "rayEnd": r,
        "fixedSample": fix,
    }.items():
        if k in v.program:
            v.program[k] = x


def draw(v):
    v.render(vertices=3)
    return np.frombuffer(f.read(components=4, dtype="f4"), dtype="f4")


f = ctx.simple_framebuffer((96, 64), components=4, dtype="f4")
f.use()
for detail, smoke, q in [(2, 0, 2), (2, 1, 2), (0, 0, 2), (2, 0, 0), (2, 1, -1)]:
    vs = [build(s, False, detail, smoke, q) for s in (old, new)]
    for args in [
        (8, 2, 128, 1),
        (2, 8, 128, 1),
        (8, 8, 8, 1),
        (9, 3, 127, 0),
        (1e6, 5, 256, 0),
        (150, 6, 140, 0),
        (138, 6, 140, 0),
        (1e6, 2, 0, 1),
    ]:
        for v in vs:
            setup(v, *args)
        a, b = map(draw, vs)
        assert np.isfinite(a).all() and np.array_equal(a, b), (args, np.max(abs(a - b)))
for detail in [0, 2]:
    vs = [build(s, False, detail, 0, 2, True) for s in (old, new)]
    for args in [(8, 2, 128, 1), (2, 8, 128, 1), (150, 6, 200, 0), (1e6, 6, 256, 0)]:
        for v in vs:
            v.program["nearSamples"] = 45
            setup(v, *args)
        a, b = map(draw, vs)
        assert np.isfinite(a).all() and np.array_equal(a, b)
print("48 pixel comparisons passed")
v = build(new, True, 2, 0, 2)
setup(v, 8, 2, 128, 1)
n = draw(v)
print("shadow calls for distances 0,2,8 then occluded:", n[0])
assert (n == 3).all(), "occluded sample still evaluated"
f = ctx.simple_framebuffer((1920, 1080), components=4, dtype="f2")
f.use()
for smoke in [0, 1]:
    vs = [build(s, False, 2, smoke, 2) for s in (old, new)]
    for e in [8, 60, 1e6]:
        for v in vs:
            setup(v, e, 2, 200, 0)
        times = [[], []]
        for k in range(56):
            for j in (k % 2, 1 - k % 2):
                with ctx.query(time=True) as t:
                    for _ in range(4):
                        vs[j].render(vertices=3)
                times[j].append(t.elapsed / 4e6)
        print(smoke, e, *[round(statistics.median(ts[8:]), 5) for ts in times])
