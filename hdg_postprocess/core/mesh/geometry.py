from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay
from hdg_postprocess.core.mesh import assembly as assembly_ops
from hdg_postprocess.core.mesh.locator import Exact2DMeshFunction


class _InsideMeshMask:
    def __init__(self, locator):
        self._locator = locator

    def __call__(self, x, y):
        return 1 if int(self._locator(x, y)) != -1 else 0


def _ensure_full_mesh(mesh):
    if not mesh.metadata.flags.combined_to_full:
        assembly_ops.recombine_full_mesh(mesh)


def _ensure_connectivity_big(mesh):
    if not mesh.metadata.flags.connectivity_big_initialized:
        create_connectivity_big(mesh)


def local_element_triangles(mesh):
    """Triangulate the reference nodes shared by every poloidal element."""
    reference = mesh.metadata.reference_element
    if reference is not None and "NodesCoord" in reference:
        return Delaunay(reference["NodesCoord"]).simplices

    element_type = mesh.mesh_parameters["element_type"]
    base_path = Path(__file__).resolve().parents[2]
    path = base_path / "data" / "triangulations_element" / f"{element_type}_P{mesh.metadata.p_order}.npy"
    if path.is_file():
        return np.load(path)
    if element_type == "triangle":
        return np.array([[0, 1, 2]])
    return np.array([[0, 1, 2], [0, 2, 3]])


def create_connectivity_big(mesh):
    _ensure_full_mesh(mesh)
    connectivity_big = mesh.global_state.connectivity[:, local_element_triangles(mesh)]
    mesh.derived_geometry.connectivity_big = connectivity_big.reshape(connectivity_big.shape[0] * connectivity_big.shape[1], 3)
    mesh.metadata.flags.connectivity_big_initialized = True


def make_mask(mesh):
    if not mesh.metadata.flags.element_locator_initialized:
        make_element_number_function(mesh)
    mesh.derived_geometry.mask = _InsideMeshMask(mesh.derived_geometry.element_locator)
    mesh.metadata.flags.mask_initialized = True


def make_element_number_function(mesh):
    _ensure_connectivity_big(mesh)
    element_numbers = np.repeat(
        np.arange(len(mesh.global_state.connectivity)),
        mesh.derived_geometry.connectivity_big.shape[0] // mesh.global_state.connectivity.shape[0],
    )
    mesh.derived_geometry.element_locator = Exact2DMeshFunction(
        mesh.global_state.vertices, mesh.derived_geometry.connectivity_big, element_numbers, limit=False, default_value=-1
    )
    mesh.metadata.flags.element_locator_initialized = True


def calculate_gauss_volumes(mesh):
    if mesh.metadata.reference_element is None:
        raise ValueError("Please, provide reference element")
    _ensure_full_mesh(mesh)

    mesh.derived_geometry.vertices_gauss = np.einsum("ij,kjh->kih", mesh.metadata.reference_element["N"], mesh.global_state.vertices[mesh.global_state.connectivity, :])
    J11_loc = np.einsum("ij,kj->ki", mesh.metadata.reference_element["Nxi"], mesh.global_state.vertices[mesh.global_state.connectivity, 0])
    J12_loc = np.einsum("ij,kj->ki", mesh.metadata.reference_element["Nxi"], mesh.global_state.vertices[mesh.global_state.connectivity, 1])
    J21_loc = np.einsum("ij,kj->ki", mesh.metadata.reference_element["Neta"], mesh.global_state.vertices[mesh.global_state.connectivity, 0])
    J22_loc = np.einsum("ij,kj->ki", mesh.metadata.reference_element["Neta"], mesh.global_state.vertices[mesh.global_state.connectivity, 1])
    detJ_loc = J11_loc * J22_loc - J12_loc * J21_loc

    mesh.derived_geometry.gauss_volumes = (
        2 * np.pi * mesh.metadata.reference_element["IPweights"][None, :] * detJ_loc[:, :] * mesh.derived_geometry.vertices_gauss[:, :, 0]
    )
    mesh.metadata.flags.gauss_volumes_initialized = True


def find_adjacent_elements(mesh, element_number):
    _ensure_full_mesh(mesh)
    vertices_numbers = mesh.global_state.connectivity[element_number]

    adjacent_numbers = []
    for number in vertices_numbers:
        idx = np.where(number == mesh.global_state.connectivity)
        for i in idx[0]:
            if i != element_number and i not in adjacent_numbers:
                adjacent_numbers.append(i)
    return adjacent_numbers
