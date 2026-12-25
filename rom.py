"""Extract free-spacecraft elastic modes from the SOFA rest mesh."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


def rigid_motion(points):
    """Map a bus twist at its center of mass to point displacements."""
    return np.concatenate((np.broadcast_to(np.eye(3), (len(points), 3, 3)),
                           np.cross(np.eye(3).T[None, :, :], points[:, None, :])
                           .transpose(0, 2, 1)), axis=2)


def tetra_geometry(points, tetrahedra):
    vertices = points[tetrahedra]
    edges = (vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1)
    volumes = np.abs(np.linalg.det(edges)) / 6
    if np.any(volumes <= 0):
        raise ValueError("Appendage mesh contains a degenerate tetrahedron")
    gradients = np.linalg.inv(edges)
    gradients = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
    return volumes, gradients


def strain_operator(gradients):
    """Return the small-strain operator with engineering shear components."""
    operator = np.zeros((len(gradients), 6, 12))
    for row, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
        operator[:, row, i::3] = gradients[:, :, j]
        if i != j:
            operator[:, row, j::3] = gradients[:, :, i]
    return operator


def assemble_appendages(points, tetrahedra, settings):
    volumes, gradients = tetra_geometry(points, tetrahedra)
    modulus, poisson = settings["young_modulus_pa"], settings["poisson_ratio"]
    shear = modulus / (2 * (1 + poisson))
    lame = 2 * shear * poisson / (1 - 2 * poisson)
    constitutive = np.diag([2 * shear] * 3 + [shear] * 3)
    constitutive[:3, :3] += lame
    size = 3 * len(points)
    stiffness = sparse.csr_matrix((size, size))
    # Batch assembly also accommodates the original high-resolution mesh.
    for start in range(0, len(tetrahedra), 4096):
        sl = slice(start, start + 4096)
        b = strain_operator(gradients[sl])
        element = (b.transpose(0, 2, 1) @ constitutive @ b) * volumes[sl, None, None]
        dofs = (3 * tetrahedra[sl, :, None] + np.arange(3)).reshape(-1, 12)
        row = np.broadcast_to(dofs[:, :, None], element.shape)
        col = np.broadcast_to(dofs[:, None, :], element.shape)
        stiffness += sparse.coo_matrix((element.ravel(), (row.ravel(), col.ravel())),
                                       shape=(size, size)).tocsr()
    # Row-sum lumping of a first-order tetrahedron gives m_element / 4 per node.
    nodal_mass = np.bincount(tetrahedra.ravel(),
                            weights=np.repeat(settings["appendage_density_kg_m3"] * volumes / 4, 4),
                            minlength=len(points))
    return stiffness, nodal_mass, gradients


def mount_transform(points, mounted):
    """Map independent bus and free-node DOFs into all FEM node DOFs."""
    free = np.flatnonzero(~mounted)
    mount = np.flatnonzero(mounted)
    mount_dofs = (3 * mount[:, None] + np.arange(3)).ravel()
    free_dofs = (3 * free[:, None] + np.arange(3)).ravel()
    return sparse.coo_matrix((
        np.r_[rigid_motion(points[mount]).ravel(), np.ones(len(free_dofs))],
        (np.r_[np.repeat(mount_dofs, 6), free_dofs],
         np.r_[np.tile(np.arange(6), len(mount_dofs)), np.arange(len(free_dofs)) + 6]),
    ), shape=(3 * len(points), 6 + len(free_dofs))).tocsr()


def mode_strain_limits(nodal_modes, tetrahedra, gradients):
    """Maximum absolute principal linear strain per unit modal amplitude."""
    limits = np.zeros(nodal_modes.shape[-1])
    for start in range(0, len(tetrahedra), 4096):
        sl = slice(start, start + 4096)
        displacements = nodal_modes[tetrahedra[sl]]
        gradient = np.einsum("evim,evj->emij", displacements, gradients[sl])
        strain = (gradient + gradient.swapaxes(-1, -2)) / 2
        limits = np.maximum(limits, np.abs(np.linalg.eigvalsh(strain)).max(axis=(0, 2)))
    return limits


def extract_modes(points, tetrahedra, mounted, settings, mode_count, candidates=None):
    stiffness, nodal_mass, gradients = assemble_appendages(points, tetrahedra, settings)
    transform = mount_transform(points, mounted)
    mass = transform.T @ sparse.diags(np.repeat(nodal_mass, 3)) @ transform
    bus_mass = settings["bus_mass_kg"]
    bus_diagonal = np.r_[np.full(3, bus_mass),
                         bus_mass * np.array(settings["bus_inertia_per_mass_m2"])]
    mass += sparse.diags(np.r_[bus_diagonal, np.zeros(mass.shape[0] - 6)])
    stiffness = (transform.T @ stiffness @ transform).tocsc()
    mass = mass.tocsc()
    # Mass whitening improves the scaling across translations, rotations and
    # light FEM nodes. A negative shift avoids the rigid nullspace.
    bus_whitener = np.linalg.inv(np.linalg.cholesky(mass[:6, :6].toarray()).T)
    whitener = sparse.block_diag((bus_whitener, sparse.diags(mass.diagonal()[6:]**-0.5)),
                                 format="csc")
    whitened = whitener.T @ stiffness @ whitener
    whitened = (whitened + whitened.T) * 0.5
    candidate_count = candidates or mode_count
    values, vectors = eigsh(whitened, k=candidate_count + 7, sigma=-1e5, tol=1e-11,
                            v0=np.random.default_rng(0).normal(size=mass.shape[0]))
    order = np.argsort(values)
    values, vectors = values[order], whitener @ vectors[:, order]
    if values[6] <= 0 or np.max(np.abs(values[:6])) > 1e-6 * values[6]:
        raise RuntimeError(f"Expected six rigid modes before the elastic spectrum, got {values[:7]}")
    elastic = vectors[:, 6:-1]
    squared = values[6:-1]
    np.testing.assert_allclose(elastic.T @ (mass @ elastic), np.eye(candidate_count), atol=1e-8)
    elastic_mass = mass @ elastic
    residual = np.linalg.norm(whitener.T @ (stiffness @ elastic - elastic_mass * squared),
                              axis=0) / squared
    if np.max(residual) > 1e-4:
        raise RuntimeError(f"Modal eigenproblem failed the residual check: {residual}")

    rigid_basis = np.vstack((np.eye(6), rigid_motion(points[~mounted]).reshape(-1, 6)))
    rigid_inertia = rigid_basis.T @ (mass @ rigid_basis)
    rigid_basis_normalized = np.linalg.solve(np.linalg.cholesky(rigid_inertia),
                                             rigid_basis.T).T
    overlap = rigid_basis_normalized.T @ (mass @ vectors[:, :6])
    np.testing.assert_allclose(np.linalg.svd(overlap, compute_uv=False), np.ones(6), atol=1e-7)
    nodal_modes = np.asarray(transform @ elastic).reshape(len(points), 3, candidate_count)
    strain = mode_strain_limits(nodal_modes, tetrahedra, gradients)
    frequency_hz = np.sqrt(squared) / (2 * np.pi)
    # Estimate static strain participation under one unit of torque per axis.
    # Allocate slots across axes so a strong direction cannot take all slots.
    participation = strain[:, None] * np.abs(elastic[3:6].T) / squared[:, None]
    if candidates is None:
        selected = np.arange(mode_count)
    else:
        selected = []
        for axis in np.arange(mode_count) % 3:
            ranking = np.argsort(-participation[:, axis], kind="stable")
            selected.append(next(index for index in ranking if index not in selected))
        selected = np.sort(selected)
    omitted = np.setdiff1d(np.arange(candidate_count), selected)
    next_frequency = frequency_hz[omitted[0]] if len(omitted) else np.sqrt(values[-1]) / (2 * np.pi)
    rigid_inverse_inertia = np.linalg.inv(rigid_inertia)[3:6, 3:6]
    return {
        "frequency_hz": frequency_hz[selected],
        "candidate_frequency_hz": frequency_hz,
        "selected_candidate_indices": selected,
        "candidate_strain_per_nm": participation,
        "next_frequency_hz": next_frequency,
        "modal_damping_per_s": settings["rayleigh_stiffness_s"] * squared[selected],
        "rigid_eigenvalues_per_s2": values[:6],
        "relative_eigen_residual": residual[selected],
        "rigid_inverse_inertia": rigid_inverse_inertia,
        "rigid_yaw_acceleration_per_nm": rigid_inverse_inertia[2, 2],
        "elastic_bus_yaw_per_amplitude": elastic[5, selected],
        "strain_per_amplitude": strain[selected],
        "bus_modes": elastic[:6, selected],
        "nodal_modes": nodal_modes[:, :, selected],
        "nodal_mass_kg": nodal_mass,
        "rest_points_m": points,
        "tetrahedra": tetrahedra,
        "mounted": mounted,
        "appendage_mass_kg": nodal_mass.sum(),
    }


def from_sofa(settings, mode_count, candidates=None):
    import Sofa.Core
    import Sofa.Simulation

    from scene import build_scene

    root = Sofa.Core.Node("root")
    try:
        _, _, appendage, tetrahedra = build_scene(root, settings, dt=0.02)
        Sofa.Simulation.init(root)
        node = appendage.getContext()
        pairs = np.asarray(node.SubsetMultiMapping.indexPairs.value).reshape(-1, 2)
        model = extract_modes(appendage.position.value.copy(), tetrahedra, pairs[:, 0] == 1,
                              settings, mode_count, candidates)
        np.testing.assert_allclose(model["appendage_mass_kg"], node.MeshMatrixMass.totalMass.value)
        return model
    finally:
        Sofa.Simulation.unload(root)


def main():
    from scene import ROOT, SPACECRAFT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacecraft", type=Path, default=SPACECRAFT)
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--candidates", type=int, help="Rank this many modes by three-axis strain participation")
    parser.add_argument("--output", type=Path, default=ROOT / "models/modal_rom_v1.npz")
    args = parser.parse_args()
    if args.modes < 1:
        parser.error("--modes must be positive")
    if args.candidates is not None and args.candidates < args.modes:
        parser.error("--candidates must be at least --modes")
    settings = json.loads(args.spacecraft.read_text())
    model = from_sofa(settings, args.modes, args.candidates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.savez_compressed(file, **model, model_version="linear_free_spacecraft_v2",
                            spacecraft_settings=json.dumps(settings, sort_keys=True),
                            mesh_sha256=hashlib.sha256((ROOT / settings["appendage_mesh"])
                                                       .read_bytes()).hexdigest())
    print(f"Elastic frequencies (Hz): {np.round(model['frequency_hz'], 4)}")
    print(f"First omitted frequency: {model['next_frequency_hz']:.4f} Hz")
    print(f"Maximum relative eigenpair residual: {model['relative_eigen_residual'].max():.2e}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
