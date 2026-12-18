from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io

from hdg_postprocess.core.solution.impurity_radiation import normalize_impurity_radiation_metadata
from hdg_postprocess.core.solution.gaussian_sources import calculate_gaussian_heating_totals
from hdg_postprocess.core.solution.plasma_sources import (
    _calculate_ohmic_view,
    _impurity_cooling_factors_for_solution,
    ionization_ion_energy_fraction,
)
from hdg_postprocess.formats import load_from_file
from hdg_postprocess.routines import atomic as atomic_ops
from hdg_postprocess.routines.atomic import (
    calculate_cx_rate_cons,
    calculate_Eiz_rate_cons,
    calculate_iz_rate_cons,
    saved_hydrogen_atomic_parameters,
)
from hdg_postprocess.routines.plasma import calculate_ohmic_source_cons

from helpers import generate_baselines, load_baseline, require_scenario_data, scenario_map


def test_ohmic_source_matches_solver_cold_temperature_safeguard():
    temperature_scale, mref = 100.0, 2.0
    temperature = np.array([0.05, 0.1, 0.55, 1.0, 2.0, -0.5, 0.0, 2.0])
    density = np.array([1., 1., 2., 1., 3., 1., 0., -1.])
    state = np.zeros((2, 4, 4))
    state[..., 0] = density.reshape(2, 4)
    state[..., 3] = (1.5 * mref * (temperature / temperature_scale) * density).reshape(2, 4)
    current = np.full((2, 4), 3.0)
    physics = {"Mref": mref, "Zeff": 2.0, "ohmic_coeff": 0.5}
    adim = {"temperature_scale": temperature_scale, "mass_scale": 2.0,
            "density_scale": 4.0, "length_scale": 3.0, "time_scale": 2.0}
    solution = SimpleNamespace(parameters={"physics": physics, "adimensionalization": adim})
    view = SimpleNamespace(solution=SimpleNamespace(conservative=state),
                           equilibrium=SimpleNamespace(jtor=current), sources=SimpleNamespace())
    coefficient = 2.0 * 0.5 * 4.0 * 2.0 * 3.0**2 / 2.0**3 * 3.0**2
    expected = np.zeros(8)
    expected[2:5] = coefficient / (temperature[2:5] / temperature_scale)**1.5 * [0.5, 1.0, 1.0]
    with np.errstate(divide="raise", invalid="raise"):
        _calculate_ohmic_view(solution, view)
    np.testing.assert_allclose(view.sources.ohmic_source.ravel(), expected)

    # Keep the existing standalone call with no temperature scale usable.
    original = calculate_ohmic_source_cons(state.reshape(-1, 4)[:5], 3.0, mref,
                                          2.0, 4.0, 3.0, 2.0, 0.5, 2.0)
    np.testing.assert_allclose(original, coefficient / (temperature[:5] / temperature_scale)**1.5)


def _gaussian_solution(physics, testcase=54):
    vertices = np.array([[[2.0, 0.0], [2.5, 0.0], [5.1, 0.0], [2.0, 3.1]]])
    volumes = np.array([[2.0, 3.0, 7.0, 11.0]])
    return SimpleNamespace(
        ndim=2,
        parameters={
            "physics": {"r_axis": 0.9, "z_axis": 0.1, **physics},
            "switches": {"testcase": testcase}, "geometry": {"Major_radius": 1.8},
            "adimensionalization": {"length_scale": 2.0, "density_scale": 10.0,
                                     "mass_scale": 3.0, "speed_scale": 4.0, "time_scale": 5.0},
        },
        mesh=SimpleNamespace(
            metadata=SimpleNamespace(flags=SimpleNamespace(gauss_volumes_initialized=True)),
            derived_geometry=SimpleNamespace(vertices_gauss=vertices, gauss_volumes=volumes),
        ),
    )


@pytest.mark.parametrize("testcase", [54, 62])
def test_gaussian_heating_integrates_fixed_and_relative_centres(testcase):
    solution = _gaussian_solution({"gaussian_sources": {
        "dr_m": [0.2, 0.0, 0.0], "dz_m": [-0.2 if testcase == 54 else 0.0, 0.0, 0.0],
        "sigmar_m": [1.0, 0.5, 1.0], "sigmaz_m": [1.0, 0.5, 1.0],
        "r_center_m": [0.0, 2.5, 3.0], "z_center_m": [0.0, 0.0, 0.0],
        "ion_power_W": [100.0, 0.0, 0.0], "electron_power_W": [200.0, 300.0, 0.0],
        "neutral_particle_rate_s-1": [0.0, 0.0, 1e20],
    }}, testcase=testcase)
    first = (2.0 + 3.0 * np.exp(-0.25)) / (2 * np.pi**2 * 2.0)
    second = (2.0 * np.exp(-1.0) + 3.0) / (2 * np.pi**2 * 2.5 * 0.5 * 0.5)
    np.testing.assert_allclose(calculate_gaussian_heating_totals(solution),
                               [100 * first, 200 * first + 300 * second])


@pytest.mark.parametrize("normalized_power", [10.0, 1e-12])
def test_legacy_gaussian_heating_uses_saved_scales_and_cutoff(normalized_power):
    solution = _gaussian_solution({
        "heating_power": normalized_power, "heating_dr": 0.1, "heating_dz": -0.1,
        "heating_sigmar": 0.5, "heating_sigmaz": 0.5, "heating_ion_fraction": 0.25,
    })
    fraction = (2.0 + 3.0 * np.exp(-0.25)) / (2 * np.pi**2 * 2.0)
    scale = 10.0 * 3.0 * 4.0**2 * 2.0**3 / 5.0
    expected = normalized_power * scale * fraction * np.array([0.25, 0.75]) if normalized_power > 1e-10 else [0.0, 0.0]
    np.testing.assert_allclose(calculate_gaussian_heating_totals(solution), expected)
    assert calculate_gaussian_heating_totals(_gaussian_solution({"heating_power": normalized_power}, testcase=62)) is None


def test_legacy_gaussian_heating_equation_fallback():
    solution = _gaussian_solution({
        "heating_power": 10.0, "heating_dr": 0.1, "heating_dz": -0.1,
        "heating_sigmar": 0.5, "heating_sigmaz": 0.5, "heating_equation": 4,
    })
    ions, electrons = calculate_gaussian_heating_totals(solution)
    assert ions == 0.0 and electrons > 0.0
    assert calculate_gaussian_heating_totals(_gaussian_solution({})) is None


def test_ionization_energy_fraction_prefers_saved_name_and_accepts_legacy_setting():
    physics = {"ionization_ion_energy_fraction": np.array([0.0]), "R_E": 1.0}
    solution = SimpleNamespace(parameters={"physics": physics})
    assert ionization_ion_energy_fraction(solution) == 0.0
    physics["ionization_ion_energy_fraction"] = 0.4
    assert ionization_ion_energy_fraction(solution) == 0.4
    del physics["ionization_ion_energy_fraction"]
    assert ionization_ion_energy_fraction(solution) == 1.0
    del physics["R_E"]
    with pytest.raises(ValueError, match="ionization_ion_energy_fraction"):
        ionization_ion_energy_fraction(solution)


def test_count_only_impurity_metadata_accepts_empty_mixture():
    metadata = normalize_impurity_radiation_metadata({"n_impurities": 0}, require_coefficients=True)
    assert metadata.n_impurities == 0
    assert metadata.impurity_names == ()
    assert metadata.impurity_concentrations.size == 0

    with pytest.raises(ValueError, match="Incomplete impurity radiation metadata"):
        normalize_impurity_radiation_metadata({"n_impurities": 1})


def test_ionization_and_charge_exchange_include_neutral_parallel_energy(monkeypatch):
    monkeypatch.setattr(atomic_ops, "calculate_iz_rate_cons", lambda *args: np.array([3.0]))
    monkeypatch.setattr(atomic_ops, "calculate_cx_rate_cons", lambda *args: np.array([5.0]))
    # Stationary ions, with normalized neutral density 0.5 and velocity 0.5.
    state = np.array([[2.0, 0.0, 3.0, 3.0, 0.5, 0.25]])
    indices = {name: i for i, name in enumerate((b"rho", b"Gamma", b"nEi", b"nEe", b"rhon", b"Gamman"))}
    gain = atomic_ops.calculate_ion_gain_due_to_iz_cons(state, {}, 2.0, 4.0, 1.0, 0.0, 2.0, indices)
    sink = atomic_ops.calculate_ion_sink_due_to_cx_cons(state, {}, 2.0, 4.0, 1.0, 2.0, 1.0, indices)
    np.testing.assert_allclose(gain, [24.0])
    np.testing.assert_allclose(sink, [-40.0])


def test_saved_impurity_cooling_uses_fit_tangents_and_rate_limits():
    coefficients = np.zeros((17, 2))
    coefficients[2, 0] = 1.0
    coefficients[0, 1] = -21.0
    physics = {
        "Mref": 1.0,
        "n_impurities": 2,
        "impurity_names": ["N", "W"],
        "impurity_concentrations": [1e-3, 1e-4],
        "impurity_cooling_coefficients_adim": coefficients,
        "impurity_cooling_temperature_limits_adim": np.exp([1.0, 2.0]),
        "impurity_cooling_log_rate_limits_adim": [-20.0, 10.0],
    }
    solution = SimpleNamespace(parameters={"physics": physics, "adimensionalization": {}})
    conservative = np.zeros((6, 4))
    conservative[:, 0] = 1.0
    conservative[:5, 3] = 1.5 * np.exp([0.0, 1.0, 1.5, 2.0, 3.0])

    cooling = _impurity_cooling_factors_for_solution(solution, conservative)
    np.testing.assert_allclose(cooling[:5, 0], np.exp([-1.0, 1.0, 2.25, 4.0, 8.0]) / 1e6)
    np.testing.assert_array_equal(cooling[:, 1], 0.0)
    np.testing.assert_array_equal(cooling[-1], 0.0)

    physics["impurity_cooling_log_rate_limits_adim"] = [-20.0, 2.0]
    with pytest.raises(ValueError, match="Impurity cooling fit 1 exceeded"):
        _impurity_cooling_factors_for_solution(solution, conservative)


def test_saved_hydrogen_rates_use_the_solver_axes_and_scales():
    # Fortran writes the density exponent axis first in HDF5.
    coefficients = np.array([[0.0, 1.0], [2.0, 0.0]])
    rates = {
        "schema_version": np.array([1]),
        "electron_temperature_limits_adim": [1.0, 2.0],
        "ion_temperature_limits_adim": [1.0, 2.0],
        "density_limits_adim": [1.0, 2.0],
        "electron_temperature_fallback_adim": 0.5,
        "ion_temperature_floor_adim": 0.25,
        "density_fallback_adim": 0.1,
        "state_tolerance_adim": 1e-20,
        "ionization_coefficients_adim": coefficients,
        "recombination_coefficients_adim": coefficients,
        "ionization_energy_coefficients_adim": coefficients,
        "recombination_energy_coefficients_adim": coefficients,
        "charge_exchange_coefficients_adim": np.array([0.0, 1.0]),
        "recombination_energy_ev": 13.6,
    }
    scales = {
        "temperature_scale": 5.0,
        "density_scale": 4.0,
        "time_scale": 2.0,
        "mass_scale": 3.0,
        "charge_scale": 6.0,
        "length_scale": 4.0,
    }
    atomic = saved_hydrogen_atomic_parameters({"physics": {"hydrogen_rates": rates}, "adimensionalization": scales})
    # Te = 3 and density = 4 in solver units. Extrapolate in Te and clamp density at 2.
    # Ti = 1.5, independent of the electron temperature.
    state = np.array([[4.0, 0.0, 9.0, 18.0]])
    np.testing.assert_allclose(calculate_iz_rate_cons(state, atomic["iz"], 5.0, 4.0, 1.0), [12 / 8e6])
    np.testing.assert_allclose(calculate_Eiz_rate_cons(state, atomic["Eiz"], 5.0, 4.0, 1.0), [12 / 4e6])
    np.testing.assert_allclose(calculate_cx_rate_cons(state, atomic["cx"], 5.0, 1.0), [1.5 / 8e6])


def _load_reference_element(path):
    ref_elem = scipy.io.loadmat(path)
    key = "refEl" if "refEl" in ref_elem else "referenceelement"
    ref_dic = {}
    ref_dic["IPcoordinates"] = ref_elem[key][0, 0][0]
    ref_dic["IPweights"] = ref_elem[key][0, 0][1][:, 0]
    ref_dic["N"] = ref_elem[key][0, 0][2]
    ref_dic["Nxi"] = ref_elem[key][0, 0][3]
    ref_dic["Neta"] = ref_elem[key][0, 0][4]
    ref_dic["IPcoordinates1d"] = ref_elem[key][0, 0][5]
    ref_dic["IPweights1d"] = ref_elem[key][0, 0][6]
    ref_dic["N1d"] = ref_elem[key][0, 0][7]
    ref_dic["N1dxi"] = ref_elem[key][0, 0][8]
    ref_dic["faceNodes"] = ref_elem[key][0, 0][9] - 1
    ref_dic["innerNodes"] = ref_elem[key][0, 0][10]
    ref_dic["faceNodes1d"] = ref_elem[key][0, 0][11] - 1
    ref_dic["NodesCoord"] = ref_elem[key][0, 0][12]
    ref_dic["NodesCoord1d"] = ref_elem[key][0, 0][13]
    ref_dic["degree"] = ref_elem[key][0, 0][14]
    return ref_dic


def test_solution_plasma_sources_surface(manifest_path, baselines_dir):
    scenarios = scenario_map(manifest_path)
    cfg = scenarios["power_balance_with_cooling"]
    require_scenario_data(cfg)
    baseline = load_baseline(baselines_dir, "power_balance_with_cooling")

    sol = load_from_file.load_HDG_solution_from_file(
        cfg["solution_path"],
        cfg["solution_base"],
        cfg.get("mesh_path"),
        cfg.get("mesh_base"),
        cfg["n_partitions"],
    )
    sol.mesh.metadata.reference_element = _load_reference_element(cfg["reference_element"])
    sol.additional_parameters.set_atomic(generate_baselines._make_atomic_params(cfg["radiation_model"]))
    sol.additional_parameters.set_neutral_diffusion(
        generate_baselines._make_dnn_params(),
        sol.parameters["adimensionalization"],
    )
    sol.parameters["physics"]["R_E"] = cfg["r_e_override"]

    _ = sol.mesh.geometry.gauss_volumes
    sol.sources.ohmic("gauss")
    sol.sources.electron_sink_iz("gauss")
    sol.sources.ion_gain_iz("gauss")
    sol.sources.cooling_factor("simple")
    sol.sources.cx("full")

    assert np.isclose(
        np.sum(sol.views.gauss.sources.ohmic_source * sol.mesh.derived_geometry.gauss_volumes), baseline["power_balance"]["ohmic_heating"]
    )
    assert np.isclose(
        np.sum(sol.views.gauss.sources.electron_sink_iz * sol.mesh.derived_geometry.gauss_volumes), baseline["power_balance"]["electron_sink_iz"]
    )
    assert np.isclose(
        np.sum(sol.views.gauss.sources.ion_gain_iz * sol.mesh.derived_geometry.gauss_volumes), baseline["power_balance"]["ion_gain_iz"]
    )
    assert sol.views.simple.sources.cooling_factor.shape[0] == baseline["mesh"]["nvertices_glob"]
    assert sol.views.glob.sources.cx_source.shape[0] == baseline["mesh"]["nelems_glob"]

    legacy_gain = sol.views.gauss.sources.ion_gain_iz.copy()
    assert np.any(legacy_gain != 0.0)
    sol.parameters["physics"]["ionization_ion_energy_fraction"] = 0.25 * cfg["r_e_override"]
    np.testing.assert_allclose(sol.sources.ion_gain_iz("gauss"), 0.25 * legacy_gain)
