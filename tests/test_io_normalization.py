import json

import h5py
import numpy as np
import pytest

from hdg_postprocess.api import load_solution
from hdg_postprocess.io import detect_mesh_format, detect_solution_format, load_mesh_data, load_solution_data
from silx.io.dictdump import h5todict

from helpers import require_scenario_data, scenario_map


def test_detect_solution_and_mesh_formats(manifest_path):
    scenarios = scenario_map(manifest_path)
    require_scenario_data(scenarios["legacy_first"])
    require_scenario_data(scenarios["embedded_k_model"])
    require_scenario_data(scenarios["legacy_mesh_west"])

    legacy_solution = h5todict(
        f"{scenarios['legacy_first']['solution_path']}{scenarios['legacy_first']['solution_base']}_1_8.h5"
    )
    embedded_solution = h5todict(
        f"{scenarios['embedded_k_model']['solution_path']}{scenarios['embedded_k_model']['solution_base']}.h5"
    )
    external_mesh = h5todict(
        f"{scenarios['legacy_mesh_west']['mesh_path']}{scenarios['legacy_mesh_west']['mesh_base']}_1_8.h5"
    )

    assert detect_solution_format(legacy_solution) == "flat_solution"
    assert detect_solution_format(embedded_solution) == "grouped_solution"
    assert detect_mesh_format(legacy_solution) == "flat_mesh"
    assert detect_mesh_format(embedded_solution) == "grouped_mesh"
    assert detect_mesh_format(external_mesh) == "flat_mesh"


def test_normalized_solution_data_matches_manifest_configuration(manifest_path):
    scenarios = scenario_map(manifest_path)
    config = scenarios["power_balance_no_heating"]
    require_scenario_data(config)

    solution_data = load_solution_data(
        config["solution_path"],
        config["solution_base"],
        None,
        None,
        config["n_partitions"],
    )

    assert solution_data.n_partitions == 1
    assert solution_data.mesh_path == config["solution_path"]
    assert solution_data.mesh_name_base == config["solution_base"]
    assert len(solution_data.raw_solutions) == 1
    assert "magnetic_field" in solution_data.raw_equilibriums[0]
    assert "boundary_flags" in solution_data.raw_solution_boundary_infos[0]


def test_normalized_mesh_data_contains_parallel_metadata(manifest_path):
    scenarios = scenario_map(manifest_path)
    config = scenarios["legacy_mesh_west"]
    require_scenario_data(config)

    mesh_data = load_mesh_data(
        config["mesh_path"],
        config["mesh_base"],
        config["n_partitions"],
    )

    assert mesh_data.n_partitions == 8
    assert mesh_data.mesh_parameters["element_type"] == "triangle"
    assert len(mesh_data.raw_vertices) == 8
    assert len(mesh_data.raw_rest_mesh_data) == 8
    assert "loc2glob_el" in mesh_data.raw_rest_mesh_data[0]


@pytest.mark.parametrize(
    ("ion_name", "electron_name"),
    [
        ("external_heating_ions", "external_heating_electrons"),
        ("external_heating_i", "external_heating_e"),
    ],
)
def test_load_solution_data_normalizes_split_external_heating(tmp_path, ion_name, electron_name):
    ion_heating = [1.0, 2.0, 3.0]
    electron_heating = [4.0, 5.0, 6.0]
    with h5py.File(tmp_path / "toy_solution.h5", "w") as h5:
        sim = h5.create_group("simulation_parameters")
        sim.create_dataset("adimensionalization/time_scale", data=[1.0])
        sim.create_dataset("switches/ohmicsrc", data=[0])
        sim.create_dataset(f"physics/{ion_name}", data=ion_heating)
        sim.create_dataset(f"physics/{electron_name}", data=electron_heating)
        for field in ("u", "u_tilde", "q"):
            h5.create_dataset(f"solution/{field}", data=np.zeros((4, 1)))
        h5.create_dataset("magnetic/magnetic_field", data=np.zeros((2, 1)))

    data = load_solution_data(f"{tmp_path}/", "toy_solution")

    np.testing.assert_array_equal(data.parameters["physics"]["external_heating_i"], ion_heating)
    np.testing.assert_array_equal(data.parameters["physics"]["external_heating_e"], electron_heating)


def test_load_solution_data_extracts_optional_transport_1d_group(tmp_path):
    path = tmp_path / "toy_solution.h5"
    with h5py.File(path, "w") as h5:
        sim = h5.create_group("simulation_parameters")
        sim.create_group("switches").create_dataset("ohmicsrc", data=np.array([0]))
        adim = sim.create_group("adimensionalization")
        adim.create_dataset("time_scale", data=np.array([1.0]))
        phys = sim.create_group("physics")
        phys.create_dataset("n0", data=np.array([1.0]))

        sol = h5.create_group("solution")
        sol.create_dataset("u", data=np.zeros((4, 1)))
        sol.create_dataset("u_tilde", data=np.zeros((4, 1)))
        sol.create_dataset("q", data=np.zeros((4, 1)))

        mag = h5.create_group("magnetic")
        mag.create_dataset("magnetic_field", data=np.zeros((2, 1)))
        mag.create_dataset("rho_pol_norm", data=[.94, 1.2])
        mag.create_dataset("topology_region", data=[3, 2])
        mag.create_dataset("region_id_private_flux", data=[3])

        mesh = h5.create_group("mesh")
        mesh.create_dataset("boundaryFlag", data=np.array([[1]]))
        mesh.create_dataset("extfaces", data=np.array([[1]]))

        tr = h5.create_group("transport_1d")
        profiles = tr.create_group("profiles")
        profiles.create_dataset("rho_grid", data=np.linspace(0.0, 1.0, 5))
        profiles.create_dataset("shell_weight", data=np.arange(5.0))
        profiles.create_dataset("U_fs", data=np.arange(10.0).reshape(5, 2))
        profiles.create_dataset("Q_rad_fs", data=np.arange(10.0).reshape(5, 2))
        coeffs = tr.create_group("coefficients")
        coeffs.create_dataset("chi_i_fs", data=np.linspace(1.0, 2.0, 5))
        coeffs.create_dataset("d_fs", data=np.linspace(3.0, 4.0, 5))
        params = tr.create_group("params")
        params.create_dataset("rho_edge", data=np.array([0.99]))

    solution_data = load_solution_data(str(tmp_path) + "/", "toy_solution", None, None, 1)

    assert solution_data.raw_transport_1d is not None
    assert np.allclose(solution_data.raw_transport_1d[0]["profiles"]["rho_grid"], np.linspace(0.0, 1.0, 5))
    assert solution_data.raw_transport_1d[0]["profiles"]["U_fs"].shape == (5, 2)
    assert solution_data.raw_transport_1d[0]["profiles"]["Q_rad_fs"].shape == (5, 2)
    assert solution_data.raw_transport_1d[0]["coefficients"]["chi_i_fs"].shape == (5,)
    assert solution_data.raw_transport_1d[0]["params"]["rho_edge"].shape == (1,)

    equilibrium = solution_data.raw_equilibriums[0]
    np.testing.assert_allclose(equilibrium["rho_pol_norm"], [.94, 1.2])
    np.testing.assert_array_equal(equilibrium["topology_region"], [3, 2])
    np.testing.assert_array_equal(equilibrium["topology_ids"]["private_flux"], [3])


@pytest.mark.parametrize("layout, epsilon", [("legacy", None), ("current", 0.0), ("current", 0.5)])
def test_load_solution_data_extracts_optional_neutral_limiter_diagnostics(tmp_path, layout, epsilon):
    dnn = np.arange(1.0, 7.0)
    phi = np.linspace(0.0, 1.0, 6)
    gamma = np.array([0.0, 0.0, 1.0, 2.0, 4.0, 8.0])
    cap = np.array([0.0, 1.0, 0.0, 2.0, 8.0, 4.0])
    path = tmp_path / "toy_solution.h5"
    with h5py.File(path, "w") as h5:
        sim = h5.create_group("simulation_parameters")
        sim.create_group("switches").create_dataset("ohmicsrc", data=np.array([0]))
        sim.create_group("adimensionalization")
        physics = sim.create_group("physics")
        if epsilon is not None:
            physics.create_dataset("neutral_flux_limiter_eps", data=[epsilon])

        sol = h5.create_group("solution")
        sol.create_dataset("u", data=np.zeros((6, 1)))
        sol.create_dataset("u_tilde", data=np.zeros((4, 1)))
        sol.create_dataset("q", data=np.zeros((12, 1)))

        mag = h5.create_group("magnetic")
        mag.create_dataset("magnetic_field", data=np.zeros((3, 1)))

        mesh = h5.create_group("mesh")
        mesh.create_dataset("boundaryFlag", data=np.array([[1]]))
        mesh.create_dataset("extfaces", data=np.array([[1]]))

        if layout == "legacy":
            limiter = h5.create_group("neutral_flux_limiter_diagnostics")
            limiter.create_dataset("Dnn", data=dnn)
        else:
            limiter = h5.create_group("diagnostics/neutral_flux_limiter/fields")
            limiter.create_dataset("dnn", data=dnn)
            limiter.create_dataset("gamma_unlimited_norm", data=gamma)
            limiter.create_dataset("gamma_cap", data=cap)
        limiter.create_dataset("phi", data=phi)

    solution_data = load_solution_data(str(tmp_path) + "/", "toy_solution", None, None, 1)

    diagnostics = solution_data.raw_neutral_flux_limiter_diagnostics[0]
    np.testing.assert_array_equal(diagnostics["Dnn"], dnn)
    np.testing.assert_array_equal(diagnostics["phi"], phi)
    if layout == "legacy":
        assert set(diagnostics) == {"Dnn", "phi"}
    else:
        np.testing.assert_array_equal(diagnostics["Gamma_unlim"], gamma)
        np.testing.assert_array_equal(diagnostics["Gamma_max"], cap)
        np.testing.assert_allclose(diagnostics["D_eff"], phi * dnn)
        np.testing.assert_allclose(diagnostics["Gamma_lim"], phi * gamma)
        huge = np.finfo(float).max
        np.testing.assert_allclose(
            diagnostics["activation_ratio"],
            [huge if epsilon > 0 else 0.0, epsilon, huge, *np.hypot(gamma[3:], epsilon) / cap[3:]],
        )


def test_load_solution_data_extracts_optional_neutral_wall_source_diagnostics(tmp_path):
    path = tmp_path / "toy_solution.h5"
    with h5py.File(path, "w") as h5:
        sim = h5.create_group("simulation_parameters")
        sim.create_group("switches").create_dataset("ohmicsrc", data=np.array([0]))
        sim.create_group("adimensionalization")
        sim.create_group("physics")

        sol = h5.create_group("solution")
        sol.create_dataset("u", data=np.zeros((6, 1)))
        sol.create_dataset("u_tilde", data=np.zeros((4, 1)))
        sol.create_dataset("q", data=np.zeros((12, 1)))

        mag = h5.create_group("magnetic")
        mag.create_dataset("magnetic_field", data=np.zeros((3, 1)))

        mesh = h5.create_group("mesh")
        mesh.create_dataset("boundaryFlag", data=np.array([[1]]))
        mesh.create_dataset("extfaces", data=np.array([[1]]))

        wall = h5.create_group("neutral_wall_sources_diagnostics")
        wall.create_dataset("element_puff_total", data=np.array([3.0]))
        wall.create_dataset("element_pump_total", data=np.array([1.0]))
        wall.create_dataset("element_net_total", data=np.array([2.0]))
        wall.create_dataset("net_flux_density", data=np.arange(6.0))

    solution_data = load_solution_data(str(tmp_path) + "/", "toy_solution", None, None, 1)

    diagnostics = solution_data.raw_neutral_wall_source_diagnostics[0]
    assert diagnostics["element_puff_total"] == 3.0
    assert diagnostics["element_pump_total"] == 1.0
    assert diagnostics["element_net_total"] == 2.0
    assert np.allclose(diagnostics["net_flux_density"], np.arange(6.0))


def test_load_solution_data_extracts_new_diagnostics_wall_sources(tmp_path):
    path = tmp_path / "toy_solution.h5"
    with h5py.File(path, "w") as h5:
        sim = h5.create_group("simulation_parameters")
        sim.create_group("switches").create_dataset("ohmicsrc", data=np.array([0]))
        sim.create_group("adimensionalization")
        sim.create_group("physics")

        sol = h5.create_group("solution")
        sol.create_dataset("u", data=np.zeros((6, 1)))
        sol.create_dataset("u_tilde", data=np.zeros((4, 1)))
        sol.create_dataset("q", data=np.zeros((12, 1)))

        mag = h5.create_group("magnetic")
        mag.create_dataset("magnetic_field", data=np.zeros((3, 1)))

        mesh = h5.create_group("mesh")
        mesh.create_dataset("boundaryFlag", data=np.array([[1]]))
        mesh.create_dataset("extfaces", data=np.array([[1]]))

        wall = h5.create_group("diagnostics/balance/neutrals/particles/nodal_wall_sources")
        wall.create_dataset("element_puff_total", data=np.array([3.0]))
        wall.create_dataset("element_pump_total", data=np.array([1.0]))
        wall.create_dataset("element_net_total", data=np.array([2.0]))
        wall.create_dataset("net_flux_density", data=np.arange(6.0))

    solution_data = load_solution_data(str(tmp_path) + "/", "toy_solution", None, None, 1)

    diagnostics = solution_data.raw_neutral_wall_source_diagnostics[0]
    assert diagnostics["element_puff_total"] == 3.0
    assert diagnostics["element_pump_total"] == 1.0
    assert diagnostics["element_net_total"] == 2.0
    assert np.allclose(diagnostics["net_flux_density"], np.arange(6.0))
    assert solution_data.saved_balance is None


@pytest.mark.parametrize("mode", ["summary", "equations", "detailed", "legacy", "off"])
def test_load_solution_exposes_saved_balance_by_path(tmp_path, mode):
    path = tmp_path / "solution.h5"
    with h5py.File(path, "w") as h5:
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
        if mode != "legacy":
            h5["simulation_parameters/switches/balance_diagnostics_mode"] = [mode.encode()]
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
        h5["solution/u"] = np.ones(6)
        h5["solution/q"] = np.zeros(12)
        h5["solution/u_tilde"] = np.ones(12)
        h5["magnetic/magnetic_field"] = np.ones((3, 3))
        h5["diagnostics/density/line_integral"] = [1.0]
        if mode == "summary":
            h5["diagnostics/summary/external_sources/energy/external"] = [17.0]
        elif mode in ("equations", "detailed"):
            h5["diagnostics/equations/nEe/rate_units"] = [b"W  "]
            h5["diagnostics/equations/nEe/physical/imbalance"] = [2.0]
            if mode == "detailed":
                h5["diagnostics/equations/nEe/physical/volume_components/radiation"] = [-20.0]
            h5["diagnostics/physical_boundary_complete"] = [0]
        elif mode == "legacy":
            h5["diagnostics/balance/plasma/particles/terms/ionization"] = [3.0]

    solution = load_solution(path)
    saved = solution.analysis.saved_balance()
    assert solution.mesh.metadata.reference_element is None
    assert not solution.metadata.flags.combined_gauss
    if mode == "summary":
        assert saved == {"summary": {"external_sources": {"energy": {"external": 17.0}}}, "mode": "summary"}
    elif mode in ("equations", "detailed"):
        assert saved["mode"] == mode
        assert saved["physical_boundary_complete"] is False
        electron = saved["equations"]["nEe"]
        assert electron["rate_units"] == "W"
        assert electron["physical"]["imbalance"] == 2.0
        if mode == "detailed":
            assert electron["physical"]["volume_components"]["radiation"] == -20.0
        else:
            assert "volume_components" not in electron["physical"]
    elif mode == "legacy":
        assert saved == {"balance": {"plasma": {"particles": {"terms": {"ionization": 3.0}}}}}
    else:
        assert saved is None
