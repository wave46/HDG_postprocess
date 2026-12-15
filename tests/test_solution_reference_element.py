import h5py
import numpy as np
import pytest

from hdg_postprocess.HDG_mesh import HDGmesh
from hdg_postprocess.api import load_solution
from hdg_postprocess.routines.interpolators import SoledgeHDG2DInterpolator


def test_load_solution_path_with_saved_reference_element(tmp_path):
    solution_file = tmp_path / "solution.h5"
    with h5py.File(solution_file, "w") as h5:
        for key, value in {
            "Ndim": [2],
            "Neq": [2],
            "switches/ohmicsrc": [0],
            "adimensionalization/specific_energy_density_scale": [1.0],
            "adimensionalization/time_scale": [1.0],
            "adimensionalization/mass_scale": [1.0],
            "physics/conservative_variable_names": [b"rho", b"Gamma"],
            "physics/physical_variable_names": [b"rho", b"u"],
        }.items():
            h5.create_dataset(f"simulation_parameters/{key}", data=value)
        for key, value in {
            "X": [[1.0, 2.0, 1.0], [0.0, 0.0, 1.0]],
            "T": [[1], [2], [3]],
            "Tb": [[1, 2, 3], [2, 3, 1]],
            "Ndim": [2],
            "Nelems": [1],
            "Nextfaces": [3],
            "Nnodes": [3],
            "Nnodesperelem": [3],
            "Nnodesperface": [2],
            "elemType": [0],
        }.items():
            h5.create_dataset(f"mesh/{key}", data=value)
        for key, value in {
            "schema_version": [1],
            "degree": [1],
            "nodes": [[-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            "edge_nodes": [-1.0, 1.0],
            "face_nodes": [[1, 2, 3], [2, 3, 1]],
            "gauss_points": [[-1 / 3], [-1 / 3]],
            "gauss_weights": [2.0],
            "shape": [[1 / 3], [1 / 3], [1 / 3]],
            "shape_xi": [[-0.5], [0.5], [0.0]],
            "shape_eta": [[-0.5], [0.0], [0.5]],
            "edge_gauss_points": [0.0],
            "edge_gauss_weights": [2.0],
            "edge_shape": [[0.5], [0.5]],
            "edge_shape_xi": [[-0.5], [0.5]],
        }.items():
            h5.create_dataset(f"mesh/reference_element/{key}", data=value)
        h5.create_dataset("solution/u", data=np.ones(6))
        h5.create_dataset("solution/q", data=np.zeros(12))
        h5.create_dataset("solution/u_tilde", data=np.ones(12))
        h5.create_dataset("magnetic/magnetic_field", data=np.ones((3, 3)))

    mesh = load_solution(solution_file).mesh
    assert mesh.metadata.p_order == 1
    np.testing.assert_array_equal(mesh.metadata.reference_element["faceNodes"], [[0, 1], [1, 2], [2, 0]])
    np.testing.assert_allclose(mesh.geometry.gauss_volumes, [[4 * np.pi / 3]])

    with h5py.File(solution_file, "a") as h5:
        del h5["mesh/reference_element"]
    assert load_solution(f"{tmp_path}/", solution_file.stem).mesh.metadata.reference_element is None


@pytest.mark.parametrize("element_type,degree", [("triangle", 2), ("quadrilateral", 8)])
def test_reference_triangulation_supports_sampling_without_a_table(element_type, degree):
    if element_type == "triangle":
        nodes = np.array([[-1, -1], [1, -1], [-1, 1], [0, -1], [0, 0], [-1, 0]])
    else:
        edge = np.linspace(-1.0, 1.0, degree + 1)
        grid = np.column_stack((np.tile(edge, edge.size), np.repeat(edge, edge.size)))
        corners = np.array([0, degree, grid.shape[0] - 1, degree * (degree + 1)])
        nodes = grid[np.r_[corners, np.setdiff1d(np.arange(grid.shape[0]), corners)[::-1]]]

    vertices = nodes + np.array([3.0, 0.0])
    connectivity = np.arange(len(nodes))[None, :]
    mesh = HDGmesh(
        raw_vertices=[vertices], raw_connectivity=[connectivity], raw_connectivity_boundary=[],
        raw_mesh_numbers=[{"Nelems": 1, "Nnodes": len(nodes), "Nextfaces": 0}],
        raw_boundary_flags=[], raw_ghost_elements=[], raw_ghost_faces=[],
        mesh_parameters={"Ndim": 2, "element_type": element_type, "nodes_per_element": len(nodes)},
        n_partitions=1,
    )
    mesh.metadata.reference_element = {"NodesCoord": nodes}
    np.testing.assert_array_equal(np.unique(mesh.geometry.connectivity_big), np.arange(len(nodes)))

    values = vertices[:, 0]**2 + 2.0 * vertices[:, 1]
    interpolator = SoledgeHDG2DInterpolator(
        vertices, values[None, :], connectivity, mesh.geometry.element_locator, nodes, element_type, degree,
    )
    np.testing.assert_allclose(interpolator(2.7, -0.5), 2.7**2 - 1.0)
    np.testing.assert_allclose(interpolator.gradient(2.7, -0.5), [5.4, 2.0])
