"""MuJoCo model of the arena, the MBot and the forklift. Robot geometry: CAD mesh and MBot_Forklift_Dimensions.pdf, in the
axle frame (x forward, y left, z = height above the floor).

Geom groups decide who sees what:
  0 arena, 2 crates, 3 cones, 4 forklift: seen by camera and lidar     1 chassis: camera only (the lidar sits on top of it)
  5 looks only (tags, floor print): camera only
"""
import mujoco
import numpy as np

from . import apriltags

FORK_EXCL = '<exclude body1="robot" body2="carriage"/><exclude body1="mast" body2="carriage"/>'
LIDAR_GROUPS = np.array([1, 0, 1, 1, 1, 0], np.uint8)
F = lambda *v: " ".join(f"{x:.6g}" for a in v for x in np.ravel(a))


def box(x0, x1, y0, y1, z0, z1, extra=""):
    return f'<geom type="box" pos="{F((x0+x1)/2, (y0+y1)/2, (z0+z1)/2)}" size="{F((x1-x0)/2, (y1-y0)/2, (z1-z0)/2)}" {extra}/>'


def decal(name, pos, normal_yaw, width, mat):
    """Flat printed square, upright, facing normal_yaw; 'right' as seen by the viewer is -90 deg from the normal."""
    c, s = np.cos(normal_yaw), np.sin(normal_yaw); r = np.array([-s, c, 0]); h = width / 2; n = np.array([c, s, 0])
    V = [np.asarray(pos) + a * h * r + b * h * np.array([0, 0, 1]) + o * n for o in (0, -0.0004) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)] * 2
    face = "0 1 2 0 2 3 4 6 5 4 7 6"
    asset = f'<mesh name="{name}" inertia="shell" vertex="{F(V)}" texcoord="{F(uv)}" face="{face}"/>'
    return asset, f'<geom type="mesh" mesh="{name}" material="{mat}" group="5" contype="0" conaffinity="0" mass="0"/>'


def robot_xml(p, forklift):
    d, B, cam = p["drive"], p["drive"]["track_half"], p["camera"]; m = d["mass"] + (p["forklift"]["mass_static"] if forklift else 0)
    com = np.array(d["com"]); rl, rr = d["wheel_radius_true"]; z0 = 0.5 * (rl + rr); mw = 0.045
    if forklift: com = (com * d["mass"] + np.array([0.05, 0, 0.11]) * p["forklift"]["mass_static"]) / m
    I = d["inertia_scale"] * (m - 2 * mw) / 12 * np.array([.13**2 + .12**2, .16**2 + .12**2, .16**2 + .13**2])
    ch = 'class="chassis"'; fy = np.degrees(2 * np.arctan(np.tan(np.radians(cam["hfov_deg"] / 2)) * cam["height"] / cam["width"]))
    nub_r = 0.010; x = []
    x.append(f'<body name="robot" pos="0 0 0"><freejoint name="root"/><inertial pos="{F(com)}" mass="{m - 2*mw:.4f}" diaginertia="{F(I)}"/>')
    x += [f'<site name="axle" pos="0 0 {z0}"/>', f'<site name="imu" pos="{F(p["imu"]["pos"])}" euler="{p["imu"]["tilt_deg"]} 0 0"/>',
          f'<site name="lidar" pos="0 0 {p["lidar"]["height"]}"/>',
          f'<camera name="cam" mode="fixed" pos="{F(cam["pos"])}" xyaxes="0 -1 0 0 0 1" fovy="{fy:.4f}"/>']
    # plates: rounded rear (PDF top view), then what stands on them
    for a, b in ((.0258, .0305), (.0693, .0741), (.1366, .1397)):
        x0 = -.099 if b > .07 else -.125
        x += [box(-.063, .045, -.065, .065, a, b, ch), box(-.100, -.063, -.048, .048, a, b, ch), box(x0 - (.001 if x0 > -.12 else 0), -.0995, -.024, .024, a, b, ch)]
    x += [box(-.089, .02, -.035, .035, .0745, .096, ch), box(-.018, .018, -.065, .065, .030, .055, ch),
          box(.0323, .050, -.0155, .016, .0538, .0805, ch), box(-.062, .035, -.035, .035, .145, .158, ch),
          f'<geom type="cylinder" pos="0 0 {(.158+.1932)/2}" size="0.0351 {(.1932-.158)/2}" {ch}/>']
    x += [f'<geom type="cylinder" pos="{a} {b} .0835" size=".0032 .053" {ch}/>' for a in (-.03, .0395) for b in (-.06, .06)]
    x.append(f'<geom name="caster" type="sphere" pos="-.1138 0 .0105" size=".0105" class="slider" friction="{d["caster_friction"]} .0001 .0001"/>')
    x.append(f'<geom name="nub" type="capsule" fromto=".039 -.013 {nub_r + d["nub_gap"]} .039 .013 {nub_r + d["nub_gap"]}" size="{nub_r}" class="slider" friction="{d["caster_friction"]} .0001 .0001"/>')
    for s, r, y in (("left", rl, B), ("right", rr, -B)):
        x.append(f'<body name="{s}_wheel" pos="0 {y} {r}"><joint name="{s}" type="hinge" axis="0 1 0" armature="{d["rotor_inertia"]}"/>'
                 f'<geom name="{s}_tyre" type="ellipsoid" size="{r} .012 {r}" mass="{mw}" class="tyre" friction="{d["friction"]} .0005 .0001"/>'
                 f'<geom type="cylinder" size="{r*.97} .012" euler="90 0 0" class="looks" rgba=".1 .1 .1 1"/></body>')
    if forklift:
        f, o = p["forklift"], 'class="mast"'
        x.append('<body name="mast">')             # its own body, so the lidar can see it
        x += [box(.049, .061, s * .0495 - .006, s * .0495 + .006, .005, .220, o) for s in (1, -1)]
        x += [box(.030, .071, -.0405, .012, .1397, .1682, o), box(.030, .061, -.0555, .0555, .1397, .143, o)]
        x.append('</body>')
        c = 'class="carriage"'
        x.append(f'<body name="carriage"><inertial pos=".085 0 .03" mass="{f["mass_moving"]}" diaginertia="6e-5 1e-4 1e-4"/>'
                 f'<joint name="lift" type="slide" axis="0 0 1" range="0 {f["stroke"]}" limited="true" damping="20" armature="0.3"/>')
        x += [box(.061, .080, -.0575, .0575, .012, .032, c)]                                    # crossbar
        x += [box(.0615, .080, s * .0515 - .006, s * .0515 + .006, .032, .069, c) for s in (1, -1)]   # sides
        x += [f'<geom type="capsule" fromto=".071 .041 .069 .071 .021 .034" size=".004" {c}/>']       # brace
        x += [box(.0635, .080, -.0369, -.0265, .030, .1607, c)]                                  # rack strip
        for s, y in (("l", .0225), ("r", -.0225)):
            x.append(box(.080, .085, y - .0135, y + .0135, .003, .028, 'class="fork"'))
            x.append(box(.085, .178, y - .0135, y + .0135, .023, .028, f'name="tine_{s}" class="fork"'))
            x.append(f'<geom name="tip_{s}" type="mesh" mesh="tip" pos="0 {y} 0" class="fork"/>')
        x.append('</body>')
    x.append('</body>')
    act = "".join(f'<general name="{s}" joint="{s}" gaintype="fixed" biastype="affine"/>' for s in ("left", "right"))
    if forklift: act += f'<position name="lift" joint="lift" kp="4000" forcerange="-{p["forklift"]["force"]} {p["forklift"]["force"]}" ctrlrange="0 {p["forklift"]["stroke"]}"/>'
    return "".join(x), act


def crate_xml(i, k, p, rng):
    """Box with two through-slots along its x axis. Odd tag on the two slot faces, even tag on the two solid ones."""
    c = p["crate"]; L, W, H = c["size"]; s0, s1 = c["slot_h"]; a, b = c["slot_y"] - c["slot_w"] / 2, c["slot_y"] + c["slot_w"] / 2
    g = f'class="crate" friction="{c["friction"]} .002 .0001" rgba="{".15 .5 .2 1" if k["color"] == "green" else ".65 .12 .1 1"}"'
    parts = [(-W / 2, W / 2, 0, s0), (-W / 2, W / 2, s1, H), (-W / 2, -b, s0, s1), (-a, a, s0, s1), (b, W / 2, s0, s1)]
    vol = [(y1 - y0) * (z1 - z0) for y0, y1, z0, z1 in parts]
    x = [box(-L / 2, L / 2, y0, y1, z0, z1, g + f' mass="{c["mass"]*v/sum(vol):.5f}"') for (y0, y1, z0, z1), v in zip(parts, vol)]
    A, tw = [], c["tag_size"] * apriltags.TOTAL / apriltags.BORDER
    for j, (yaw, tid, r) in enumerate(((0, k["id"], L), (np.pi, k["id"], L), (np.pi / 2, k["id"] + 1, W), (-np.pi / 2, k["id"] + 1, W))):
        s, ge = decal(f"crate{i}_tag{j}", (np.cos(yaw) * (r / 2 + .0006), np.sin(yaw) * (r / 2 + .0006), c["tag_z"]), yaw, tw, f"tag{tid}")
        A.append(s); x.append(ge)
    q = (np.cos(k["yaw"] / 2), 0, 0, np.sin(k["yaw"] / 2))
    return "".join(A), f'<body name="crate{i}" pos="{k["x"]:.5f} {k["y"]:.5f} 0.0002" quat="{F(q)}"><freejoint name="crate{i}"/>{"".join(x)}</body>'


def build(world, p, forklift=False, rng=None, look=0.0, dt=0.0025):
    """Compile the model. look: strength of the visual randomisation (light, colours, floor print)."""
    rng = rng or np.random.default_rng(0); a = p["arena"]; W, A, tag_ids = [], [], set()
    u = lambda lo, hi, size=None: (lo + hi) / 2 + min(look, 1.0) * (hi - lo) / 2 * rng.uniform(-1, 1, size)
    H, wall_rgb, post_rgb = a["height"], np.clip(u(.6, .95) + u(-.04, .04, 3), 0, 1), np.clip(u(.35, .8) + u(-.08, .08, 3), 0, 1)
    for x, y, th in world.posts:
        W.append(f'<geom type="box" pos="{F(x, y, H/2)}" size="{F(a["post"]/2, a["post"]/2, H/2)}" euler="0 0 {np.degrees(th):.4f}" class="arena" rgba="{F(post_rgb, 1)}"/>')
    for x0, y0, x1, y1 in world.panels:
        W.append(f'<geom type="box" pos="{F((x0+x1)/2, (y0+y1)/2, H/2)}" size="{F(np.hypot(x1-x0, y1-y0)/2, a["wall"]/2, H/2)}" euler="0 0 {np.degrees(np.arctan2(y1-y0, x1-x0)):.4f}" class="arena" rgba="{F(wall_rgb, 1)}"/>')
    n = 16; r, h = a["cone_radius"], a["cone_height"]
    if len(world.cones):
        v = [[q * np.cos(t), q * np.sin(t), z] for q, z in ((r, 0), (r * .15, h)) for t in np.arange(n) * 2 * np.pi / n]
        A.append(f'<mesh name="cone" vertex="{F(v)}"/>')
    for i, (x, y) in enumerate(world.cones):     # free to move: knocking one over is visible in the truth
        W.append(f'<body name="cone{i}" pos="{x:.5f} {y:.5f} 0.0005"><freejoint/><geom type="mesh" mesh="cone" group="3" mass="0.03" friction=".6 .005 .0001" rgba=".95 .45 .05 1"/></body>')
    for i, t in enumerate(world.tags):
        s, g = decal(f"wall_tag{i}", (t["x"] + np.cos(t["yaw"]) * .0006, t["y"] + np.sin(t["yaw"]) * .0006, t["z"]), t["yaw"], t["size"] * apriltags.TOTAL / apriltags.BORDER, f"tag{t['id']}")
        A.append(s); W.append(g); tag_ids.add(t["id"])
        if t.get("stand"):                        # fixed to the floor: a bump shows up as a "tag_stand" hit, not as a moved tag
            w, h, d = t["stand"]; x, y = world.board(t).mean(0)
            W.append(f'<body name="tag_stand{i}" pos="{F(x, y, h/2)}" euler="0 0 {np.degrees(t["yaw"]):.4f}"><geom type="box" size="{F(d/2, w/2, h/2)}" class="arena" rgba="{F(wall_rgb, 1)}"/></body>')
    for i, k in enumerate(world.crates):
        s, b = crate_xml(i, k, p, rng); A.append(s); W.append(b); tag_ids |= {k["id"], k["id"] + 1}
    ro, act = robot_xml(p, forklift); files = {}
    if forklift:
        A.append(f'<mesh name="tip" vertex="{F([[.178, s*.0135, z] for s in (1,-1) for z in (.023, .028)] + [[.198, s*.006, z] for s in (1,-1) for z in (.025, .028)])}"/>')
    for i in sorted(tag_ids):                     # paper is not perfectly black and white, and has a white margin of its own
        im = np.where(apriltags.image(i) > 0, u(225, 255), u(5, 35)).astype(np.uint8)
        im = np.kron(im[::-1], np.ones((24, 24), np.uint8)); files[f"tag{i}.png"] = _png(np.repeat(im[:, :, None], 3, 2))    # MuJoCo reads textures bottom row first
        A.append(f'<texture name="tag{i}" type="2d" file="tag{i}.png"/><material name="tag{i}" texture="tag{i}" specular="{u(0, .3):.3f}" shininess=".3"/>')
    files["floor.png"] = _png(terrazzo(rng, u(90, 190)))
    A.append(f'<texture name="floor" type="2d" file="floor.png"/><material name="floor" texture="floor" texrepeat="2.5 2.5" texuniform="true" reflectance="{u(.0, .2):.3f}" specular=".3"/>')
    lo, hi = world.segments().reshape(-1, 2).min(0), world.segments().reshape(-1, 2).max(0); mid = (lo + hi) / 2
    lights = "".join(f'<light pos="{F(mid + u(-1.5, 1.5, 2), u(2.2, 3.2))}" dir="{F(u(-.2, .2, 2), -1)}" diffuse="{F(np.full(3, u(.25, .5)))}" specular=".2 .2 .2" castshadow="{"true" if j == 0 else "false"}"/>' for j in range(2))
    xml = f"""<mujoco model="mbot_sim"><compiler angle="degree" autolimits="true"/>
<option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="30"><flag multiccd="enable"/></option>
<visual><global offwidth="1280" offheight="960"/><map znear="0.002" zfar="20"/><quality shadowsize="2048"/><headlight ambient="{F(np.full(3, u(.25, .5)))}" diffuse=".1 .1 .1" specular="0 0 0"/></visual>
<statistic extent="4" center="{F(mid, .1)}"/>
<default>
 <geom solref="0.004 1" solimp="0.95 0.99 0.0005"/>
 <default class="arena"><geom group="0" contype="1" conaffinity="2" friction=".5 .005 .0001"/></default>
 <default class="chassis"><geom group="1" contype="2" conaffinity="5" mass="0" rgba=".25 .25 .28 1" friction=".4 .005 .0001"/></default>
 <default class="slider"><geom group="1" contype="2" conaffinity="1" mass="0" priority="1" condim="3" rgba=".2 .3 .8 1"/></default>
 <default class="tyre"><geom group="1" contype="2" conaffinity="1" priority="1" condim="4" rgba=".1 .1 .1 1"/></default>
 <default class="looks"><geom group="5" contype="0" conaffinity="0" mass="0"/></default>
 <default class="mast"><geom group="4" contype="2" conaffinity="5" mass="0" rgba=".93 .6 .15 1" friction=".4 .005 .0001"/></default>
 <default class="carriage"><geom group="4" contype="2" conaffinity="5" mass="0" rgba=".93 .6 .15 1" friction=".4 .005 .0001"/></default>
 <default class="fork"><geom group="4" contype="2" conaffinity="5" mass="0" rgba=".88 .42 .1 1" friction=".35 .005 .0001"/></default>
 <default class="crate"><geom group="2" contype="5" conaffinity="7" condim="4"/></default>
</default>
<asset>{"".join(A)}</asset>
<worldbody>{lights}<geom name="floor" type="plane" size="0 0 .05" material="floor" group="5" contype="1" conaffinity="6"/>{"".join(W)}{ro}</worldbody>
<contact>{FORK_EXCL if forklift else ""}<exclude body1="robot" body2="left_wheel"/><exclude body1="robot" body2="right_wheel"/></contact>
<actuator>{act}</actuator>
<sensor><gyro name="gyro" site="axle"/><accelerometer name="accel" site="imu"/><gyro name="imu_gyro" site="imu"/></sensor></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml, files)
    for q, s in enumerate(("left", "right")):     # DC motor: torque = K (w_free - w)
        J = .5 * (d_mass(p) * p["firmware"]["wheel_radius"] ** 2) + p["drive"]["rotor_inertia"]; K = J / p["drive"]["motor_tau"][q]
        i = m.actuator(s).id; m.actuator_gainprm[i, 0] = K; m.actuator_biasprm[i, 2] = -K
    return m, xml


def d_mass(p): return 1.60        # mass the motor time constants were measured with (robot without forklift) [A]


def terrazzo(rng, base, n=512):
    import cv2
    im = np.full((n, n, 3), base, np.float32) + rng.normal(0, 3, (n, n, 1)).astype(np.float32)
    for _ in range(1500):
        c = tuple(int(v) for v in rng.integers(0, n, 2)); g = float(np.clip(base + rng.normal(0, 28), 20, 250))
        cv2.ellipse(im, c, tuple(int(v) for v in rng.integers(1, 7, 2)), float(rng.uniform(0, 180)), 0, 360, (g, g + rng.normal(0, 4), g + rng.normal(0, 6)), -1)
    return np.clip(im, 0, 255).astype(np.uint8)


def _png(a):
    import cv2
    return cv2.imencode(".png", a[:, :, ::-1])[1].tobytes()
