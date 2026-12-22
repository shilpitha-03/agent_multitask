"""Author assets/scenes/so101_sharpener_cube/scene.usd: a digital twin of the real SO101 sharpener/cube setup.

Run with the Isaac Python (needs only pxr, no running app):
    isaaclab -p scripts/build_so101_sharpener_cube_scene.py             # scene.usd (flat mat)
    isaaclab -p scripts/build_so101_sharpener_cube_scene.py --mat v2    # scene_mat_v2.usd (twin v4: measured warp)
    isaaclab -p scripts/build_so101_sharpener_cube_scene.py --mat v2 --objects v2   # scene_mat_v2_obj_v2.usd (twin v5)

Frame: robot base at the origin facing +x, z up, metres. Measurements come from the MuJoCo twin
(so101-sim calibration workspace, not published): cup positions fitted from real demos, object sizes from the real objects.
Textures/colours come from the user's photos (scripts/so101_sharpener_cube_textures.py).
"""

import json
import math
import struct
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[1] / "assets" / "scenes" / "so101_sharpener_cube"

# --- layout / sizes --------------------------------------------------------------------------------------------
BROWN_CUP_XY = (0.3517, 0.0347)  # beige tape roll with a blue core ("brown cup")
RED_CUP_XY = (0.3424, -0.0407)  # red plastic cup with a pink scalloped liner
TAPE = dict(r_out=0.036, wall=0.003, h=0.048)
RED_CUP = dict(r_bot=0.026, r_top=0.037, h=0.042, wall=0.0015, lobes=16, dip=0.004)
CUBE = 0.025
CUBE_MASS = 0.012
# Objects v2 (twin v5, --objects v2 / SO101_OBJECTS=v2): the user's measurements (tape measure and scale, 2026-12-08).
# Cube and sharpener sizes and the sharpener mass (10 g) were confirmed as above. Cup masses not measured (kept).
OBJECTS_V2 = dict(
    tape=dict(r_out=0.040, wall=0.0025, h=0.049),  # outer 80 mm, inner 75 mm, 49 mm tall
    red_cup=dict(r_bot=0.0325, r_top=0.0375, h=0.050, wall=0.0002, lobes=16, dip=0.004),  # party cup 65/75 mm, 50 mm, 0.2 mm
    cube_mass=0.002,  # polystyrene, ~2 g
    brown_cup_xy=(0.379, 0.035), red_cup_xy=(0.379, -0.050),  # = placement.py CUPS_XY for v2 (8.5 cm apart)
)
# Objects v2b (twin v5b, chosen by the user 2026-12-08): v2 with the cubes kept at 12 g. With the real 2 g the rigid
# cube is squeezed out of the closing jaws in replays of real grasps (6/6 cube replays fail; real polystyrene is soft
# and grips). 12 g is a stand-in for the missing foam contact compliance, not a measured value.
OBJECTS_V2B = dict(OBJECTS_V2, cube_mass=0.012)
SHARP_HALF = json.loads((ROOT / "sharpener.json").read_text())["half_size"]
# White canvas box, measured on the real setup: 57 cm wide (y) x 59 cm deep (x). The robot is clamped at the open
# 57 cm edge with its pan axis (y = 0) 30 cm from the left wall; the base's back edge (x = -0.03) is at that edge.
BOX = dict(back=-0.03, front=-0.03 + 0.59, left=0.30, right=0.30 - 0.57, height=0.60)
MAT_CAMERA_SCALE = (0.61, 0.79, 0.605)  # linear RGB multipliers on the photo textures, see build(); x0.55 after
# matching mat brightness at real poses (checks/tune_mat_blur.py: compromise between the far and the close-up view)
WALL_CAMERA_SCALE = (1.37, 1.21, 1.44)  # the phone photos under-expose the white canvas
MAT_TILE_M = 0.13  # physical size of one repeat of mat_navy_fabric.png
WALL_TILE_M = 0.05  # physical size of one repeat of wall_white_canvas.png

# --- colours (linear albedo): sampled from the photos (white-balanced to the canvas wall), then corrected against
# real wrist frames at real poses (checks/compare_camera.py). The phone photos oversaturate: the real plastics
# reflect some green/blue, so the reds and the blue core render lighter and less saturated on the wrist camera.
COL = {
    "red_cup": (0.70, 0.07, 0.065),
    "pink_liner": (0.84, 0.31, 0.36),
    "tape": (0.34, 0.27, 0.14),
    "tape_edge": (0.45, 0.40, 0.26),
    "blue_core": (0.01, 0.07, 0.155),
    "red_cube": (0.55, 0.19, 0.12),
    "yellow_cube": (0.83, 0.61, 0.025),
    "black_plastic": (0.012, 0.012, 0.013),
    "steel": (0.55, 0.55, 0.53),
}


def smooth_normals(points, faces):
    p = np.asarray(points, float)
    n = np.zeros_like(p)
    for f in faces:
        for i in range(1, len(f) - 1):
            fn = np.cross(p[f[i]] - p[f[0]], p[f[i + 1]] - p[f[0]])
            for k in (f[0], f[i], f[i + 1]):
                n[k] += fn
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def add_mesh(stage, path, points, faces, material=None, uvs=None, normals=True, collision=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points]))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    if normals:
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in smooth_normals(points, faces)]))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if uvs is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, uv)) for uv in uvs]))
    pts = np.asarray(points)
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))])
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(collision)
    return mesh


def preview_material(stage, name, color=None, texture=None, roughness=0.8, metallic=0.0, clearcoat=0.0, texture_scale=None):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
    if texture:
        st = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./textures/{texture}")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        if texture_scale is not None:
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*texture_scale, 1.0))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def physics_material(stage, name, static_friction, dynamic_friction, restitution=0.0):
    mat = UsdShade.Material.Define(stage, f"/World/PhysicsMaterials/{name}")
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_friction)
    api.CreateDynamicFrictionAttr(dynamic_friction)
    api.CreateRestitutionAttr(restitution)
    return mat


def bind_physics(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def rigid_body(stage, path, pos, mass, yaw=0.0):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(mass)
    return xf


def collision_box(stage, path, size, pos, yaw=0.0, pitch=0.0):
    """Invisible box collider, rotated by `pitch` about its own y axis and then by `yaw` about world z."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.MakeInvisible()
    cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
    cz, sz_, cy, sy = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    cube.AddOrientOp().Set(Gf.Quatf(cz * cy, -sz_ * sy, cz * sy, sz_ * cy))  # q_yaw * q_pitch (w, x, y, z)
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def revolve(profile, n, radial_fn=None):
    """Surface of revolution. profile = [(r, z), ...]; radial_fn(theta, r, z) -> (r, z) can scallop/flute it."""
    pts, faces = [], []
    m = len(profile)
    for i in range(n):
        t = 2 * math.pi * i / n
        for r, z in profile:
            if radial_fn:
                r, z = radial_fn(t, r, z)
            pts.append((r * math.cos(t), r * math.sin(t), z))
    for i in range(n):
        j = (i + 1) % n
        for k in range(m - 1):
            faces.append([i * m + k, j * m + k, j * m + k + 1, i * m + k + 1])
    return pts, faces


def disk(r, z, n, up=True):
    pts = [(0, 0, z)] + [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]
    faces = [[0, 1 + i, 1 + (i + 1) % n] if up else [0, 1 + (i + 1) % n, 1 + i] for i in range(n)]
    return pts, faces


def flip(faces):
    return [f[::-1] for f in faces]


def read_stl(path):
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    tris = np.frombuffer(data, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n, offset=84)
    v = tris["v"].reshape(-1, 3).astype(float)
    uniq, inv = np.unique(np.round(v, 7), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3).tolist()


# Mat v3 (visual-fidelity stage, opt-in --mat v3 / SO101_MAT=v3): the v2 surface, plus the dark mat continuing up
# the three canvas walls. ESTIMATED, not measured: the real mat/wall boundary in 582 real wrist frames at all poses is
# explained (camera unchanged, residual <= 3 px except ~-8 px at survey) by a boundary 4.2 cm above the mat surface at
# the measured wall positions (so101-sim/ (calibration workspace, not published) validation/camera_calib_v4.py, real_replay_validation_v2/camera/
# wall_seam_fit.json). To be confirmed with a tape measure.
MAT_SKIRT_H = 0.042
# Mat v4: the same boundary height, but the mat rises at 45 deg (a cove: base MAT_SKIRT_H in front of the wall, top at
# the wall). The vertical v3 skirt faces the robot and gets only grazing light from the overhead lamp of appearance v2,
# so it rendered as a dark band the real frames do not show (the real mat curls up into a lit cove). Visual only.


def mat_profile(version):
    """(x_m, lift_m) knots of the mat's top surface: v1 flat, v2 measured warp (real_robot.json mat_profile_v2);
    v3 / v4 = the v2 surface (plus the wall skirt / cove, built separately)."""
    version = "v2" if version in ("v3", "v4") else version
    if version == "v1":
        return np.array([-1.0, 1.0]), np.zeros(2)
    p = json.loads((ROOT / "real_robot.json").read_text())[f"mat_profile_{version}"]
    return np.asarray(p["x_m"], float), np.asarray(p["lift_m"], float)


def build(mat="v1", objects="v1"):
    out_name = "scene" + ("" if mat == "v1" else f"_mat_{mat}") + ("" if objects == "v1" else f"_obj_{objects}") + ".usd"
    tape, red_cup, cube_mass, brown_xy, red_xy, floor_k = TAPE, RED_CUP, CUBE_MASS, BROWN_CUP_XY, RED_CUP_XY, 1.6
    if objects in ("v2", "v2b"):  # floor collider 1.4 x r_bot so its corners stay inside the cup's base
        o = OBJECTS_V2 if objects == "v2" else OBJECTS_V2B
        tape, red_cup, cube_mass, brown_xy, red_xy, floor_k = o["tape"], o["red_cup"], o["cube_mass"], o["brown_cup_xy"], o["red_cup_xy"], 1.4
    elif objects != "v1":
        raise ValueError(objects)
    stage = Usd.Stage.CreateNew(str(ROOT / out_name))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    m = {k: preview_material(stage, k, color=c, roughness=0.6) for k, c in COL.items()}
    m["red_cup"] = preview_material(stage, "red_cup_plastic", color=COL["red_cup"], roughness=0.25, clearcoat=0.5)
    m["pink_liner"] = preview_material(stage, "pink_liner_plastic", color=COL["pink_liner"], roughness=0.3)
    m["black_plastic"] = preview_material(stage, "black_plastic_glossy", color=COL["black_plastic"], roughness=0.3)
    m["steel"] = preview_material(stage, "steel_blade", color=COL["steel"], roughness=0.25, metallic=1.0)
    m["red_cube"] = preview_material(stage, "red_foam", color=COL["red_cube"], roughness=0.9)
    m["yellow_cube"] = preview_material(stage, "yellow_foam", color=COL["yellow_cube"], roughness=0.9)
    # The wrist USB camera sees the navy mat as dark teal, a hue shift its per-channel gain cannot model: a linear
    # colour scale on the photo texture (fitted against real wrist frames, tune_lights.py) makes up the rest.
    m["mat"] = preview_material(stage, "navy_fabric_mat", texture="mat_navy_fabric.png", roughness=0.95,
                                texture_scale=MAT_CAMERA_SCALE)
    m["wall"] = preview_material(stage, "white_canvas_wall", texture="wall_white_canvas.png", roughness=0.9,
                                 texture_scale=WALL_CAMERA_SCALE)

    felt = physics_material(stage, "felt", 1.0, 0.9)
    foam = physics_material(stage, "foam", 0.9, 0.8)
    plastic = physics_material(stage, "plastic", 0.6, 0.5)

    # --- navy fabric mat (whole floor of the box) + static collider -------------------------------------------
    x0, x1, y0, y1 = BOX["back"] - 0.2, BOX["front"], BOX["right"], BOX["left"]
    if mat == "v1":
        quad = [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]
        add_mesh(stage, "/World/Mat/visual", quad, [[0, 1, 2, 3]], m["mat"], normals=False,
                 uvs=[(p[0] / MAT_TILE_M, p[1] / MAT_TILE_M) for p in quad])
        ground = collision_box(stage, "/World/Mat/collider", (x1 - x0, y1 - y0, 0.02), ((x0 + x1) / 2, (y0 + y1) / 2, -0.01))
        bind_physics(ground.GetPrim(), felt)
    else:
        # warped mat (twin v4): the surface follows the measured piecewise-linear lift(x) (flat across y)
        kx, kh = mat_profile(mat)
        xs = np.unique(np.concatenate([np.arange(x0, x1 + 1e-9, 0.01), kx[(kx > x0) & (kx < x1)], [x1]]))
        hs = np.interp(xs, kx, kh)
        pts = [(x, y, h) for x, h in zip(xs, hs) for y in (y0, y1)]
        faces = [[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(len(xs) - 1)]
        add_mesh(stage, "/World/Mat/visual", pts, faces, m["mat"], normals=False,
                 uvs=[(p[0] / MAT_TILE_M, p[1] / MAT_TILE_M) for p in pts])
        # collider: one 2 cm thick box per linear piece, top face on the profile, 1 cm overlap at the joints
        bx = np.unique(np.concatenate([[x0], kx[(kx > x0) & (kx < x1)], [x1]]))
        for i, (xa, xb) in enumerate(zip(bx[:-1], bx[1:])):
            ha, hb = np.interp([xa, xb], kx, kh)
            ang = math.atan2(hb - ha, xb - xa)
            length = math.hypot(xb - xa, hb - ha) + 0.01
            cx, cz = (xa + xb) / 2 + 0.01 * math.sin(ang), (ha + hb) / 2 - 0.01 * math.cos(ang)  # 1 cm below the top
            box = collision_box(stage, f"/World/Mat/collider_{i:02d}", (length, y1 - y0, 0.02), (cx, (y0 + y1) / 2, cz), pitch=-ang)
            bind_physics(box.GetPrim(), felt)

    if mat in ("v3", "v4"):  # mat skirt (v3, vertical) / cove (v4, 45 deg): the mat continues MAT_SKIRT_H up the walls
        kx, kh = mat_profile(mat)
        c = MAT_SKIRT_H if mat == "v4" else 0.0  # how far in front of the wall the rise starts
        f, b, l, r = BOX["front"] - 0.001, BOX["back"], BOX["left"] - 0.001, BOX["right"] + 0.001
        lf, lb = float(np.interp(f, kx, kh)), float(np.interp(f - c, kx, kh))
        strips = {"front": [(f - c, l - c, lb), (f - c, r + c, lb), (f, r, lf + MAT_SKIRT_H), (f, l, lf + MAT_SKIRT_H)]}
        xs = np.unique(np.concatenate([np.arange(b, f - c, 0.01), [f - c]]))
        for name, yy in (("left", l), ("right", r)):
            yin = yy - c if name == "left" else yy + c
            pts = [p for x in xs for p in ((x, yin, float(np.interp(x, kx, kh))), (x, yy, float(np.interp(x, kx, kh)) + MAT_SKIRT_H))]
            faces = [[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(len(xs) - 1)]
            if name == "right":
                faces = [fc[::-1] for fc in faces]
            add_mesh(stage, f"/World/MatSkirt/{name}", pts, faces, m["mat"], normals=False,
                     uvs=[(p[0] / MAT_TILE_M, p[2] / MAT_TILE_M) for p in pts])
        q = np.array(strips["front"], float)
        add_mesh(stage, "/World/MatSkirt/front", q, [[0, 1, 2, 3]], m["mat"], normals=False,
                 uvs=[(p[1] / MAT_TILE_M, p[2] / MAT_TILE_M) for p in q])

    # --- white canvas box: front, left, right walls + ceiling; open behind the robot ---------------------------
    f, b, l, r, h = BOX["front"], BOX["back"], BOX["left"], BOX["right"], BOX["height"]
    walls = {  # corners counter-clockwise seen from inside the box, uv from the wall's own (u, v) metres
        "front": [(f, l, 0), (f, r, 0), (f, r, h), (f, l, h)],
        "left": [(b, l, 0), (f, l, 0), (f, l, h), (b, l, h)],
        "right": [(f, r, 0), (b, r, 0), (b, r, h), (f, r, h)],
        "ceiling": [(b, l, h), (f, l, h), (f, r, h), (b, r, h)],
    }
    for name, q in walls.items():
        q = np.array(q, float)
        u_len, v_len = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
        uv = [(0, 0), (u_len / WALL_TILE_M, 0), (u_len / WALL_TILE_M, v_len / WALL_TILE_M), (0, v_len / WALL_TILE_M)]
        add_mesh(stage, f"/World/Walls/{name}", q, [[0, 1, 2, 3]], m["wall"], uvs=uv, normals=False)

    # --- cubes -----------------------------------------------------------------------------------------------
    for name, xy in (("red_cube", (0.25, -0.05)), ("yellow_cube", (0.25, 0.0))):
        body = rigid_body(stage, f"/World/{name}", (*xy, CUBE / 2), cube_mass)
        geom = UsdGeom.Cube.Define(stage, f"/World/{name}/geom")
        geom.CreateSizeAttr(CUBE)
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(m[name])
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        bind_physics(body.GetPrim(), foam)

    # --- sharpener: CAD body (convex hull collider) + steel blade and screw on top --------------------------------
    sx, sy, sz = SHARP_HALF
    body = rigid_body(stage, "/World/sharpener", (0.25, 0.05, sz), 0.010, yaw=math.pi / 2)
    pts, faces = read_stl(ROOT / "sharpener.stl")
    add_mesh(stage, "/World/sharpener/body", pts, faces, m["black_plastic"], normals=False, collision="convexHull")
    blade = UsdGeom.Cube.Define(stage, "/World/sharpener/blade")
    blade.CreateSizeAttr(1.0)
    blade.AddTranslateOp().Set(Gf.Vec3d(sx * 0.12, 0, sz - 0.0004))
    blade.AddScaleOp().Set(Gf.Vec3f(sx * 1.24, sy * 0.4, 0.0006))
    UsdShade.MaterialBindingAPI.Apply(blade.GetPrim()).Bind(m["steel"])
    screw = UsdGeom.Cylinder.Define(stage, "/World/sharpener/screw")
    screw.CreateRadiusAttr(0.0014)
    screw.CreateHeightAttr(0.0008)
    screw.AddTranslateOp().Set(Gf.Vec3d(-sx * 0.2, 0, sz))
    UsdShade.MaterialBindingAPI.Apply(screw.GetPrim()).Bind(m["steel"])
    bind_physics(body.GetPrim(), plastic)

    # --- red cup: smooth red frustum, pink liner with 16 rounded lobes on the rim -------------------------------
    rc = red_cup
    body = rigid_body(stage, "/World/red_cup", (*red_xy, 0), 0.015)
    n, lobes, dip = 128, rc["lobes"], rc["dip"]

    def scallop(t, r, z):
        lobe = abs(math.cos(lobes / 2 * t))  # 1 at lobe centres, 0 at the pointed dips
        top_w = max(0.0, (z - rc["h"] * 0.6) / (rc["h"] * 0.4))  # flutes fade in over the top 40%
        return r * (1 + 0.035 * lobe * top_w), z - dip * (1 - lobe) * (z >= rc["h"] - 1e-9)

    zs = np.linspace(0, rc["h"], 12)
    outer = [(rc["r_bot"] + (rc["r_top"] - rc["r_bot"]) * z / rc["h"], z) for z in zs]
    inner = [(r - rc["wall"], z) for r, z in outer[::-1]]
    pts, faces = revolve(outer + inner, n, scallop)  # outer up, over the rim, inner down
    k_rim = len(outer) - 1
    red_faces = [fc for i, fc in enumerate(faces) if i % (len(outer) + len(inner) - 1) < k_rim]
    pink_faces = [fc for i, fc in enumerate(faces) if i % (len(outer) + len(inner) - 1) >= k_rim]
    add_mesh(stage, "/World/red_cup/outer", pts, red_faces, m["red_cup"])
    add_mesh(stage, "/World/red_cup/liner", pts, pink_faces, m["pink_liner"])
    p, fc = disk(rc["r_bot"] - rc["wall"], 0.0015, 64)
    add_mesh(stage, "/World/red_cup/floor", p, fc, m["pink_liner"], normals=False)
    p, fc = disk(rc["r_bot"], 0.0, 64, up=False)
    add_mesh(stage, "/World/red_cup/bottom", p, fc, m["red_cup"], normals=False)
    tilt = math.atan2(rc["r_top"] - rc["r_bot"], rc["h"])
    slant = math.hypot(rc["r_top"] - rc["r_bot"], rc["h"])
    nseg = 20
    seg = 2 * math.pi * rc["r_top"] / nseg * 1.15
    for i in range(nseg):
        a = 2 * math.pi * i / nseg
        r = (rc["r_bot"] + rc["r_top"]) / 2 - rc["wall"] / 2
        collision_box(stage, f"/World/red_cup/col_wall{i:02d}", (0.002, seg, slant),
                      (r * math.cos(a), r * math.sin(a), rc["h"] / 2), yaw=a, pitch=tilt)
    collision_box(stage, "/World/red_cup/col_floor", (rc["r_bot"] * floor_k, rc["r_bot"] * floor_k, 0.003), (0, 0, 0.0015))
    bind_physics(body.GetPrim(), plastic)

    # --- tape roll ("brown cup"): beige outside, blue core inside, open bottom -----------------------------------
    t = tape
    body = rigid_body(stage, "/World/brown_cup", (*brown_xy, 0), 0.030)
    r_in = t["r_out"] - t["wall"]
    p, fc = revolve([(t["r_out"], 0), (t["r_out"], t["h"])], 96)
    add_mesh(stage, "/World/brown_cup/outer", p, fc, m["tape"])
    p, fc = revolve([(r_in, 0), (r_in, t["h"])], 96)
    add_mesh(stage, "/World/brown_cup/core", p, flip(fc), m["blue_core"])
    p, fc = revolve([(r_in, t["h"]), (t["r_out"], t["h"])], 96)
    add_mesh(stage, "/World/brown_cup/rim", p, flip(fc), m["tape_edge"])
    nseg = 24
    seg = 2 * math.pi * t["r_out"] / nseg * 1.15
    for i in range(nseg):
        a = 2 * math.pi * i / nseg
        r = t["r_out"] - t["wall"] / 2
        collision_box(stage, f"/World/brown_cup/col_wall{i:02d}", (t["wall"], seg, t["h"]),
                      (r * math.cos(a), r * math.sin(a), t["h"] / 2), yaw=a)
    bind_physics(body.GetPrim(), plastic)

    stage.GetRootLayer().Save()
    print("wrote", ROOT / out_name)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default="v1", help="v1: flat mat -> scene.usd (default); v2: measured warp -> scene_mat_v2.usd; v3: v2 + mat skirt up the walls (estimated); v4: v2 + 45 deg mat cove to the same height")
    ap.add_argument("--objects", default="v1", help="v1: as built (default); v2: measured cup sizes and spacing, 2 g cubes; v2b: as v2 with 12 g cubes")
    a = ap.parse_args()
    build(a.mat, a.objects)
