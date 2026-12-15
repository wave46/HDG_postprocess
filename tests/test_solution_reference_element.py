import h5py
import numpy as np

from hdg_postprocess.api import load_solution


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
    np.testing.assert_array_equal(mesh.metadata.reference_element["faceNodes"], [[0, 1], [1, 2], [2, 0]])
    np.testing.assert_allclose(mesh.geometry.gauss_volumes, [[4 * np.pi / 3]])

    with h5py.File(solution_file, "a") as h5:
        del h5["mesh/reference_element"]
    assert load_solution(f"{tmp_path}/", solution_file.stem).mesh.metadata.reference_element is None
