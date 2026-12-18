import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

from hdg_postprocess.api import load_solution


def test_3d_physical_overview_uses_element_traces_and_angular_widths(tmp_path):
    with h5py.File(tmp_path / "checkpoint.h5", "w") as h5:
        sim = h5.create_group("simulation_parameters")
        for key, value in {
            "Ndim": [3],
            "Neq": [4],
            "switches/ohmicsrc": [0],
            "adimensionalization/density_scale": [2.0],
            "adimensionalization/speed_scale": [5.0],
            "adimensionalization/temperature_scale": [3.0],
            "adimensionalization/specific_energy_density_scale": [1.0],
            "adimensionalization/time_scale": [1.0],
            "adimensionalization/mass_scale": [1.0],
            "numerics/Number_of_elements_in_the_toroidal_direction": [2],
            "numerics/Polynomial_degree_in_the_toroidal_direction": [1],
            "physics/Mref": [1.0],
            "physics/conservative_variable_names": [b"rho", b"Gamma", b"nEi", b"nEe"],
            "physics/physical_variable_names": [b"rho", b"u", b"Ti", b"Te"],
            "physics/weak_boundary_state/model": [b"weak"],
        }.items():
            sim.create_dataset(key, data=value)
        mesh = h5.create_group("mesh")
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
            "toroidal": [0.0, 0.25, 1.0],
        }.items():
            mesh.create_dataset(key, data=value)

        # Two separate traces at the shared angle. Set nEe proportional to rho * Te.
        state = [[1, 1, 2, 1], [2, 4, 8, 4], [3, 9, 18, 12], [4, 16, 40, 32]]
        h5.create_dataset("solution/u", data=np.repeat(state, 3, axis=0).ravel())
        h5.create_dataset("solution/q", data=np.zeros(4 * 3 * 3 * 4))
        h5.create_dataset("solution/u_tilde", data=np.zeros(4))
        h5.create_dataset("magnetic/magnetic_field", data=np.zeros((3, 9)))

    solution = load_solution(f"{tmp_path}/", "checkpoint")
    assert "model" in solution.parameters["physics"]["weak_boundary_state"]

    # Means of the converted fields, with angular element weights 1/4 and 3/4.
    average_expected = np.array([6.0, 15.0, 3.5, 9.75])
    right_trace_expected = np.array([6.0, 15.0, 3.0, 8.0])
    fig, _, average = solution.plot.physical_overview()
    slice_fig, axes, shared_plane = solution.plot.physical_overview(plane=1)
    mesh_ax = solution.mesh.plot.full()
    try:
        np.testing.assert_allclose(average, np.tile(average_expected, (3, 1)))
        np.testing.assert_allclose(shared_plane, np.tile(right_trace_expected, (3, 1)))
        assert axes.shape == (2, 2)
        assert mesh_ax.collections
        with pytest.raises(ValueError, match="plane must be an integer"):
            solution.plot.physical_overview(plane=3)
        with pytest.raises(NotImplementedError, match="Full solution assembly supports 2D solutions only"):
            solution.fields.physical(view="full")

        solution.raw.solutions[0][:, 1] = 0.0
        zero_fig, _, zero_flow = solution.plot.physical_overview(plane=0)
        plt.close(zero_fig)
        np.testing.assert_array_equal(zero_flow[:, 1], 0.0)
    finally:
        plt.close(fig)
        plt.close(slice_fig)
        plt.close(mesh_ax.figure)
