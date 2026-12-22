"""Blender 4 background worker. Projection labels are amodal and do not trace refraction."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

single = sys.argv[-4] == "single"
out = Path(sys.argv[-3])
seed = int(sys.argv[-2])
size = int(sys.argv[-1])
rng = np.random.default_rng(seed)
u = rng.uniform
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 24
scene.cycles.seed = seed
scene.cycles.use_denoising = False
scene.cycles.transmission_bounces = 10
scene.cycles.max_bounces = 14
scene.render.resolution_x = size
scene.render.resolution_y = size
scene.render.resolution_percentage = 100
scene.world = bpy.data.worlds.new("World")
scene.world.color = (0.3, 0.3, 0.3)


def material(color, ior=None):
    mat = bpy.data.materials.new("material")
    mat.use_nodes = True
    node = mat.node_tree.nodes.get("Principled BSDF")
    node.inputs["Base Color"].default_value = (*color, 1)
    node.inputs["Roughness"].default_value = u(0.01, 0.08) if ior else u(0.2, 0.8)
    if ior:
        node.inputs["Transmission Weight"].default_value = 1
        node.inputs["IOR"].default_value = ior
    return mat


def cube(pos, dims, color):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    obj = bpy.context.object
    obj.dimensions = dims
    obj.data.materials.append(material(color))
    return obj


# World unit = 100 mm. Ring polygons are shared by rendering and volume integration.
H = u(2.2, 3.2)
wall = u(0.014, 0.042)
floor = u(0.08, 0.2)
R = u(0.32, 0.44)
shape = ["cylindrical", "rectangular", "elliptical", "irregular"][seed % 4]
aspect = u(0.55, 0.82) if shape == "elliptical" else 1.0
exponent = 9 if shape == "rectangular" else 2
shoulder = u(0.61, 0.79)
neck = u(0.24, 0.42)
punt = u(0.005, 0.09)
full = u(0.84, 0.92)
fill = [floor / H, full, u(0.16, full), u(0.16, full), u(0.16, full)][seed % 5]
phi = np.arange(48) * math.tau / 48


def ring(z, inside=False, scale=1.0):
    r = R * np.interp(
        z / H,
        [0, 0.02, shoulder - 0.06, shoulder, shoulder + 0.07, 0.96, 0.98, 1],
        [0.94, 1, 1, 0.84, neck, neck, neck + 0.06, neck + 0.06],
    )
    if shape == "irregular":
        r *= 1 + 0.09 * np.sin(z / H * 16)
    e = 2 / (exponent if z / H < shoulder else 2)

    def sp(x):
        return np.sign(x) * abs(x) ** e

    return np.stack(
        (
            scale * (r - wall * inside) * sp(np.cos(phi)),
            scale * (r * aspect - wall * inside) * sp(np.sin(phi)),
            np.full_like(phi, z),
        ),
        axis=1,
    )


def sides(start, end, inside):
    return [ring(z, inside) for z in np.linspace(start, end, 72)]


outer = sides(0, H, False)


def cavity(end):
    return [
        ring(floor + punt, True, 0.15),
        ring(floor + punt * 0.6, True, 0.46),
    ] + sides(floor, end, True)


def water(end):
    rows = cavity(end) + [ring(end - 0.008, True, 0.94), ring(end - 0.012, True, 0.7)]
    return [r * [0.9995, 0.9995, 1] for r in rows]


def loft(rows):
    vertices = np.concatenate(rows)
    faces = []
    for k in range(len(rows) - 1):
        for j in range(48):
            a, b = k * 48 + j, k * 48 + (j + 1) % 48
            faces.extend([(a, b, b + 48), (a, b + 48, a + 48)])
    for offset, direction in [(0, -1), (len(vertices) - 48, 1)]:
        for j in range(1, 47):
            tri = (offset, offset + j, offset + j + 1)
            faces.append(tri if direction == 1 else tri[::-1])
    return vertices, faces


def volume(rows):
    v, f = loft(rows)
    a, b, c = v[np.asarray(f)].transpose(1, 0, 2)
    return abs(np.sum(a * np.cross(b, c))) / 6 * 1000


def mesh(name, rows, mat):
    v, f = loft(rows)
    data = bpy.data.meshes.new(name)
    data.from_pydata(v.tolist(), [], f)
    data.update()
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


glass_ior = u(1.46, 1.56)
liquid_ior = u(1.33, 1.41)
glass_color = [(0.96, 0.99, 1), (0.48, 0.75, 0.49), (0.75, 0.49, 0.25)][seed % 3]
liquid_color = (0.99, 0.99, 1) if seed % 4 == 0 else tuple(u(0.22, 0.96, 3))
mesh("glass", outer + cavity(H)[::-1], material(glass_color, glass_ior))
wet = water(fill * H) if fill * H > floor + punt + 0.015 else []
if wet:
    # Offset by 0.02 mm to avoid coincident dielectric surfaces.
    mesh("liquid", wet, material(liquid_color, liquid_ior))
label = []
if seed % 3 == 1:
    label = [ring(H * z, False, 1.005) for z in np.linspace(0.22, 0.54, 20)]
    mesh("paper", label, material(u(0.2, 0.96, 3)))
cube((0, 0, -0.08), (10, 9, 0.16), (0.18, 0.07, 0.025))
cube((0, 3.1, 2), (12, 0.2, 6), (0.2, 0.11, 0.08))
for z in [] if single else [0, 1.6, 3.2]:
    cube((0, 2.4, z), (9, 1, 0.08), (0.3, 0.15, 0.07))
    for x in np.linspace(-3, 3, 14):
        height = u(0.7, 1.36)
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=16,
            radius=u(0.1, 0.19),
            depth=height,
            location=(x, 2.4, z + height / 2),
        )
        bpy.context.object.data.materials.append(material(u(0.03, 0.34, 3)))
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=16, radius=0.065, depth=0.24, location=(x, 2.4, z + height + 0.1)
        )
        bpy.context.object.data.materials.append(material((0.08, 0.04, 0.01)))
occ = None
if seed % 7 == 6:
    occ = cube((-0.36, -0.65, 0.42), (0.38, 0.33, 0.84), u(0.1, 0.8, 3))
target = Vector((0, 0, H / 2))
for pos in [(-2, -2, u(2, 5)), (2, 1, u(1, 4)), (0, 1, 4)]:
    bpy.ops.object.light_add(type="AREA", location=pos)
    lamp = bpy.context.object
    lamp.data.energy = u(80, 400)
    lamp.data.color = u(0.55, 1, 3)
    lamp.data.size = u(0.4, 2.0)
    lamp.rotation_euler = (target - lamp.location).to_track_quat("-Z", "Y").to_euler()
lens = u(42, 72)
bpy.ops.object.camera_add(
    location=(u(-0.65, 0.65), -H * lens / 29, H / 2 + u(-0.28, 0.28))
)
cam = bpy.context.object
cam.data.lens = lens
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam
bpy.context.view_layer.update()
scene.render.filepath = str(out) + ".png"
bpy.ops.render.render(write_still=True)


def tree(rows):
    v, f = loft(rows)
    return BVHTree.FromPolygons(v.tolist(), f, all_triangles=True)


trees = [
    tree(outer),
    tree(cavity(H)),
    tree(wet) if wet else None,
    tree(label) if label else None,
]
if occ:
    trees.append(
        BVHTree.FromPolygons(
            [occ.matrix_world @ v.co for v in occ.data.vertices],
            [list(p.vertices) for p in occ.data.polygons],
        )
    )
m = np.zeros((11, size, size), np.uint8)
depth = np.zeros((size, size), np.float32)
loc = cam.location
rotation = cam.matrix_world.to_quaternion()


def project(z):
    return 1 - world_to_camera_view(scene, cam, Vector((0, 0, z))).y


for y in range(size):
    for x in range(size):
        ray = rotation @ Vector(
            (
                (x + 0.5) / size - 0.5,
                0.5 - (y + 0.5) / size,
                -lens / cam.data.sensor_width,
            )
        )
        ray.normalize()
        p, _, _, d = trees[0].ray_cast(loc, ray)
        if p is None:
            continue
        depth[y, x] = d * 100
        m[0, y, x] = 1
        for channel, t in zip((2, 1, 7, 9), trees[1:]):
            if t and t.ray_cast(loc, ray)[0] is not None:
                m[channel, y, x] = 1
        m[3, y, x] = p.z / H > shoulder + 0.07
        m[4, y, x] = abs(p.z / H - shoulder) <= 0.07
        m[5, y, x] = p.z < floor
        m[8, y, x] = not (m[7, y, x] or m[9, y, x])
        if (
            wet
            and m[1, y, x]
            and abs(y - size * project(fill * H)) <= max(1, size * 0.004)
        ):
            m[10, y, x] = 1
np.savez_compressed(
    str(out) + ".npz",
    masks=m,
    depth=depth,
    outer=np.array(outer) * 100,
    inner=np.array(cavity(H)) * 100,
    water=np.array(wet) * 100,
)
row = {
    "image": out.name + ".png",
    "annotation": out.name + ".npz",
    "bottle_id": out.name,
    "group": out.name,
    "shape": shape,
    "full": 1 - full,
    "level": (project(fill * H) - project(H)) / (project(0) - project(H))
    if wet
    else 1.0,
    "height_mm": H * 100,
    "nominal_capacity_ml": volume(water(full * H)),
    "actual_ml": volume(wet) if wet else 0.0,
    "visible": bool(np.any(m[10] & m[8])),
    "source": "simulation",
    "glass": ["clear", "green", "brown"][seed % 3],
    "lighting": "area",
    "transparency": "transparent",
    "glass_ior": glass_ior,
    "liquid_ior": liquid_ior,
    "camera": {
        "lens_mm": lens,
        "matrix": np.array(cam.matrix_world).tolist(),
        "size": size,
    },
    "version": "cycles2",
    "seed": seed,
    "background": "single" if single else "bar",
    "classes": [
        "bottle",
        "liquid",
        "interior",
        "neck",
        "shoulder",
        "base",
        "cap",
        "label",
        "transparent",
        "occluded",
        "surface",
    ],
}
tmp = Path(str(out) + ".pending")
tmp.write_text(json.dumps(row))
tmp.replace(Path(str(out) + ".json"))
