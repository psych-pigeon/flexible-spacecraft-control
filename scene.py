"""SOFA scene for the free bus and four flexible appendages."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import Sofa.Core

from scenario import FixedTarget


ROOT = Path(__file__).resolve().parent
SPACECRAFT = ROOT / "config/spacecraft.json"
DEFAULT_CASE = ROOT / "config/cases/fixed_target_30deg.json"

PLUGINS = [
    "AnimationLoop",
    "IO.Mesh",
    "LinearSolver.Direct",
    "LinearSystem",
    "Mapping.Linear",
    "Mapping.NonLinear",
    "Mass",
    "MechanicalLoad",
    "ODESolver.Backward",
    "SolidMechanics.FEM.Elastic",
    "StateContainer",
    "Topology.Container.Constant",
    "Visual",
]


def rotation(quaternion):
    """Body-to-world rotation for a SOFA quaternion in xyzw order."""
    xyz = np.asarray(quaternion[:3])
    w = quaternion[3]
    return np.column_stack([
        axis + 2 * np.cross(xyz, np.cross(xyz, axis) + w * axis)
        for axis in np.eye(3)
    ])


class BusInertia(Sofa.Core.Controller):
    """Express the bus inertia in SOFA's world-frame rigid velocity coordinates."""

    def __init__(self, rigid, mass, gyro, settings):
        super().__init__(name="busInertia")
        self.rigid = rigid
        self.mass = mass
        self.gyro = gyro
        self.mass_kg = settings["bus_mass_kg"]
        self.inertia_per_mass = np.diag(settings["bus_inertia_per_mass_m2"])

    def onAnimateBeginEvent(self, _event):
        attitude = rotation(self.rigid.position.value[0, 3:])
        inertia = attitude @ self.inertia_per_mass @ attitude.T
        self.mass.vertexMass.value = " ".join(map(str, [self.mass_kg, 1, *inertia.ravel()]))
        omega = self.rigid.velocity.value[0, 3:]
        gyro = -np.cross(omega, self.mass_kg * (inertia @ omega))
        self.gyro.forces.value = [[0, 0, 0, *gyro]]


class SlewController(Sofa.Core.Controller):
    """Drive the single yaw wheel before each SOFA integration step."""

    def __init__(self, bus, wrench, case, settings):
        super().__init__(name="slewController")
        self.bus = bus
        self.wrench = wrench
        self.case = case
        self.wheel_inertia = settings["wheel_inertia_kg_m2"]
        self.efficiency = settings["wheel_motor_efficiency"]
        self.idle_power = settings["wheel_idle_power_w"]
        self.reset_wheel()

    def reset_wheel(self):
        self.torque = self.momentum = self.energy = 0.0
        self.power = self.idle_power

    def onAnimateBeginEvent(self, event):
        time = round(self.getContext().getTime(), 12)
        if time == 0:
            self.reset_wheel()
        dt = event["dt"]
        attitude = rotation(self.bus.position.value[0, 3:])
        omega = self.bus.velocity.value[0, 3:]
        self.torque = self.case.motor_torque(time, attitude, omega)
        next_momentum = self.momentum + self.torque * dt
        speed_mid = (self.momentum + next_momentum) / (2 * self.wheel_inertia)
        self.power = self.idle_power + max(self.torque * speed_mid, 0.0) / self.efficiency
        self.energy += self.power * dt
        wheel_axis = attitude[:, 2]
        bus_torque = -self.torque * wheel_axis - np.cross(omega, self.momentum * wheel_axis)
        self.wrench.forces.value = [[0, 0, 0, *bus_torque]]
        self.momentum = next_momentum


def convert_appendage(path, legacy_path):
    """Convert the supplied ASCII Gmsh 4.1 mesh to SOFA's Gmsh 2.2 format."""
    lines = iter(path.read_text().splitlines())
    if next(lines) != "$MeshFormat" or next(lines).split() != ["4.1", "0", "8"]:
        raise ValueError("Expected an ASCII Gmsh 4.1 mesh")
    for line in lines:
        if line == "$PhysicalNames":
            names = [next(lines).split(maxsplit=2) for _ in range(int(next(lines)))]
            mount_tag = next(int(tag) for dim, tag, name in names
                             if dim == "2" and name == '"mount_bus"')
        elif line == "$Entities":
            counts = list(map(int, next(lines).split()))
            for _ in range(sum(counts[:2])):
                next(lines)
            mount_faces = set()
            for _ in range(counts[2]):
                fields = next(lines).split()
                if str(mount_tag) in fields[8:8 + int(fields[7])]:
                    mount_faces.add(int(fields[0]))
        elif line == "$Nodes":
            blocks, count, *_ = map(int, next(lines).split())
            nodes = {}
            for _ in range(blocks):
                _, _, parametric, size = map(int, next(lines).split())
                if parametric:
                    raise ValueError("Parametric Gmsh nodes are unsupported")
                tags = [int(next(lines)) for _ in range(size)]
                nodes.update((tag, next(lines)) for tag in tags)
            if len(nodes) != count:
                raise ValueError("Gmsh node count mismatch")
        elif line == "$Elements":
            blocks = int(next(lines).split()[0])
            tetrahedra = []
            mount_nodes = set()
            for _ in range(blocks):
                dim, entity, kind, size = map(int, next(lines).split())
                for _ in range(size):
                    _, *tags = map(int, next(lines).split())
                    if dim == 3:
                        if kind != 4:
                            raise ValueError("Expected first-order tetrahedra")
                        tetrahedra.append(tags)
                    if dim == 2 and entity in mount_faces:
                        if kind != 2:
                            raise ValueError("Expected triangular mount faces")
                        mount_nodes.update(tags)
            break

    if not tetrahedra or not mount_nodes:
        raise ValueError("Appendage mesh requires tetrahedra and tagged mount nodes")
    indices = {tag: i for i, tag in enumerate(sorted(nodes))}
    with legacy_path.open("w") as out:
        out.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(nodes)}\n")
        for tag, index in indices.items():
            out.write(f"{index + 1} {nodes[tag]}\n")
        out.write(f"$EndNodes\n$Elements\n{len(tetrahedra)}\n")
        for index, tags in enumerate(tetrahedra, 1):
            vertices = " ".join(str(indices[tag] + 1) for tag in tags)
            out.write(f"{index} 4 0 {vertices}\n")
        out.write("$EndElements\n")
    return np.array(sorted(indices[tag] for tag in mount_nodes))


def mount_indices_v22(path):
    lines = iter(path.read_text().splitlines())
    for line in lines:
        if line == "$PhysicalNames":
            names = [next(lines).split(maxsplit=2) for _ in range(int(next(lines)))]
            mount_tag = next(int(tag) for dim, tag, name in names
                             if dim == "2" and name == '"mount_bus"')
        elif line == "$Nodes":
            node_count = int(next(lines))
            indices = {int(next(lines).split()[0]): i for i in range(node_count)}
        elif line == "$Elements":
            mount_ids = set()
            for _ in range(int(next(lines))):
                _, kind, n_tags, *fields = map(int, next(lines).split())
                if kind == 2 and n_tags and fields[0] == mount_tag:
                    mount_ids.update(fields[n_tags:])
            if not mount_ids:
                raise ValueError("No triangles in physical group mount_bus")
            return np.array(sorted(indices[tag] for tag in mount_ids))
    raise ValueError("Missing Gmsh mesh sections")


def build_scene(root, settings, dt, quaternion=(0, 0, 0, 1), flexible=True):
    root.gravity = [0, 0, 0]
    root.dt = dt
    root.addObject("RequiredPlugin", pluginName=[
        *("Sofa.Component." + plugin for plugin in PLUGINS),
        "Sofa.GL.Component.Rendering3D",
    ])
    root.addObject("DefaultAnimationLoop")
    plant = root.addChild("plant")
    plant.addObject("EulerImplicitSolver", rayleighMass=0,
                    rayleighStiffness=settings["rayleigh_stiffness_s"] if flexible else 0)
    plant.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixd")
    plant.addObject("MatrixLinearSystem")

    scale = settings["mesh_scale_m"]
    com = np.array(settings["bus_com_m"])
    attitude = rotation(quaternion)
    bus = plant.addChild("bus")
    rigid = bus.addObject("MechanicalObject", name="rigid", template="Rigid3d",
                          position=[[0, 0, 0, *quaternion]])
    inertia = attitude @ np.diag(settings["bus_inertia_per_mass_m2"]) @ attitude.T
    mass_value = [settings["bus_mass_kg"], 1, *inertia.ravel()]
    mass = bus.addObject("UniformMass", vertexMass=" ".join(map(str, mass_value)))
    wrench = bus.addObject("ConstantForceField", indices=[0], forces=[[0.] * 6])
    gyro = bus.addObject("ConstantForceField", name="gyroscopicTorque", indices=[0],
                         forces=[[0.] * 6])
    bus.addObject(BusInertia(rigid, mass, gyro, settings))

    visual = bus.addChild("visual")
    loader = visual.addObject("MeshSTLLoader", name="surface",
                              filename=str(ROOT / settings["bus_mesh"]),
                              scale=scale, translation=(-com).tolist())
    visual.addObject("OglModel", name="model", src=loader.getLinkPath(), color="0.65 0.70 0.80 1")
    visual.addObject("RigidMapping", input=rigid.getLinkPath(), output="@model")

    if not flexible:
        return rigid, wrench, None, None

    mount = bus.addChild("mount")
    free = plant.addChild("free")
    combined = free.addChild("appendages")
    mount.addChild(combined)
    path = ROOT / settings["appendage_mesh"]
    with path.open() as source:
        next(source)
        version = next(source).split()
    if version == ["2.2", "0", "8"]:
        fixed_indices = mount_indices_v22(path)
        mesh = combined.addObject("MeshGmshLoader", filename=str(path))
        nodes, tetrahedra = np.array(mesh.position.value), np.array(mesh.tetrahedra.value)
    else:
        # Convert only for the SOFA import and keep the original export intact.
        with TemporaryDirectory() as directory:
            legacy_path = Path(directory) / "appendages.msh"
            fixed_indices = convert_appendage(path, legacy_path)
            mesh = combined.addObject("MeshGmshLoader", filename=str(legacy_path))
            nodes, tetrahedra = np.array(mesh.position.value), np.array(mesh.tetrahedra.value)
            combined.removeObject(mesh)
    local = nodes * scale - com
    world = local @ attitude.T
    free_indices = np.setdiff1d(np.arange(len(local)), fixed_indices)
    mounted = mount.addObject("MechanicalObject", name="mounted", template="Vec3d",
                              position=world[fixed_indices])
    mount.addObject("RigidMapping", input=rigid.getLinkPath(), output=mounted.getLinkPath(),
                    initialPoints=local[fixed_indices], globalToLocalCoords=False)
    independent = free.addObject("MechanicalObject", name="independent", template="Vec3d",
                                 position=world[free_indices])

    combined.addObject("MeshTopology", position=world, tetrahedra=tetrahedra)
    deformable = combined.addObject("MechanicalObject", name="deformable", template="Vec3d",
                                    position=world, showObject=False)
    pairs = np.empty((len(local), 2), dtype=int)
    pairs[free_indices, 0] = 0
    pairs[free_indices, 1] = np.arange(len(free_indices))
    pairs[fixed_indices, 0] = 1
    pairs[fixed_indices, 1] = np.arange(len(fixed_indices))
    combined.addObject("SubsetMultiMapping", input=[independent.getLinkPath(), mounted.getLinkPath()],
                       output=deformable.getLinkPath(), indexPairs=pairs.ravel().tolist())
    combined.addObject("MeshMatrixMass", massDensity=settings["appendage_density_kg_m3"],
                       lumping=True)
    combined.addObject("TetrahedronFEMForceField", method="large",
                       youngModulus=settings["young_modulus_pa"],
                       poissonRatio=settings["poisson_ratio"])
    return rigid, wrench, deformable, tetrahedra


def createScene(root):
    settings = json.loads(SPACECRAFT.read_text())
    case = FixedTarget(**json.loads(DEFAULT_CASE.read_text()))
    bus, wrench, appendages, tetrahedra = build_scene(root, settings, case.physics_dt_s)
    root.addObject(SlewController(bus, wrench, case, settings))
    # For a positively oriented tetrahedron these faces point outward. Interior
    # faces occur twice when orientation is ignored.
    faces = tetrahedra[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, indices, counts = np.unique(np.sort(faces, axis=1), axis=0,
                                   return_index=True, return_counts=True)
    visual = appendages.getContext().addChild("visual")
    surface = visual.addObject(
        "OglModel", name="appendageSurface", position=appendages.position.value,
        triangles=faces[indices[counts == 1]], color="0.8 0.62 0.25 1",
        handleDynamicTopology=False,
    )
    # Update the OglModel through a mapping so SOFA refreshes its render buffers.
    visual.addObject("IdentityMapping", input=appendages.getLinkPath(),
                     output=surface.getLinkPath())
    root.addObject("VisualStyle", displayFlags="showVisualModels")
    return root
