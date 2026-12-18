import numpy as np
import scipy.io
import pytest
from types import SimpleNamespace

from hdg_postprocess.api import load_reference_element, load_solution
from hdg_postprocess.core.solution import analysis as analysis_ops
from hdg_postprocess.core.solution import boundary as boundary_ops
from hdg_postprocess.formats import load_from_file

from helpers import generate_baselines, load_baseline, load_manifest, require_scenario_data, scenario_map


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


def test_boundary_wall_sources_are_zero_when_moved_to_elements():
    solution = SimpleNamespace(
        parameters={
            "switches": {"neutral_wall_sources_in_elements": np.array([1])},
            "physics": {"puff": 1.0, "cryopump_power": 10.0},
        }
    )
    boundary_context = {
        "solution": np.ones((2, 3, 5)),
        "solution_skeleton": np.ones((2, 3, 5)),
        "boundary_condition_code": np.array([[56, 55, 50], [55, 56, 50]]),
        "cryopump_power": 10.0,
    }

    assert np.allclose(boundary_ops._calculate_gamma_puff_wall(solution, boundary_context), 0.0)
    assert np.allclose(boundary_ops._calculate_gamma_pump_wall(solution, boundary_context), 0.0)


def test_power_balance_sums_repeated_species(monkeypatch):
    monkeypatch.setattr(analysis_ops, "calculate_volumetric_sources", lambda solution: None)
    monkeypatch.setattr(analysis_ops, "calculate_power_losses_to_wall", lambda solution: None)
    solution = SimpleNamespace(
        parameters={"physics": {
            "n_impurities": 3, "impurity_names": ["N", "W", "N"], "impurity_concentrations": [1e-3, 1e-4, 1e-4],
        }},
        summary=SimpleNamespace(
            sources=SimpleNamespace(
                ohmic_source_total=20.0,
                electron_sink_iz_total=0.0, electron_sink_rec_total=0.0, electron_gain_rec_total=0.0,
                ion_gain_iz_total=0.0, ion_sink_rec_total=0.0, ion_sink_cx_total=0.0,
                electron_sink_cooling_factor_total=14.0,
                impurity_radiation_species_names=["N", "W", "N"],
                impurity_radiation_total_by_species=[5.0, 7.0, 2.0],
                gaussian_heating_i_total=None, gaussian_heating_e_total=None,
            ),
            boundary=SimpleNamespace(ion_energy_sheath_loss_total=0.0, electron_energy_sheath_loss_total=0.0),
        ),
    )
    balance = analysis_ops.calculate_power_balance(solution)
    assert balance["impurity_radiation_by_species"] == {"N": 7.0, "W": 7.0}
    assert sum(balance["impurity_radiation_by_species"].values()) == balance["electron_sink_cooling_factor"]


def test_power_balance_adds_gaussian_and_file_based_heating(monkeypatch):
    monkeypatch.setattr(analysis_ops, "calculate_volumetric_sources", lambda solution: None)
    monkeypatch.setattr(analysis_ops, "calculate_power_losses_to_wall", lambda solution: None)
    solution = SimpleNamespace(
        parameters={"physics": {"external_heating_e": [], "external_heating_i": []}},
        summary=SimpleNamespace(
            sources=SimpleNamespace(
                ohmic_source_total=20.0,
                electron_sink_iz_total=0.0, electron_sink_rec_total=0.0, electron_gain_rec_total=0.0,
                ion_gain_iz_total=0.0, ion_sink_rec_total=0.0, ion_sink_cx_total=0.0,
                external_heating_e_total=3.0, external_heating_i_total=2.0,
                gaussian_heating_i_total=7.0, gaussian_heating_e_total=11.0,
            ),
            boundary=SimpleNamespace(ion_energy_sheath_loss_total=1.0, electron_energy_sheath_loss_total=2.0),
        ),
    )
    balance = analysis_ops.calculate_power_balance(solution)
    assert balance["gaussian_heating_i"] == 7.0
    assert balance["gaussian_heating_e"] == 11.0
    assert balance["gaussian_heating"] == 18.0
    assert balance["external_heating"] == 5.0
    assert balance["total_heating"] == 43.0
    assert balance["power_balance"] == 40.0


@pytest.mark.parametrize("previous_summary", ["full", "parallel_heat", "boundary_subset"])
def test_solution_analysis_surface(manifest_path, baselines_dir, previous_summary):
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

    boundary_summary = sol.analysis.boundary_summary()
    if previous_summary == "parallel_heat":
        # Same selection used by the notebook's parallel OMP / Eich helper.
        sol.analysis.boundary_summary(
            variables=["q_i_par_skeleton", "q_e_par_skeleton", "b_n", "normal_vector"],
        )
        assert "q_i_tot_dep_bc_skeleton" not in sol.summary.boundary.profile
    elif previous_summary == "boundary_subset":
        boundary_ids = np.unique(sol.raw.boundary_infos[0]["boundary_flags"])
        sol.analysis.boundary_summary(
            boundaries=[int(boundary_ids[0])],
            variables=["q_i_tot_dep_bc_skeleton", "q_e_tot_dep_bc_skeleton"],
        )
        assert sol.summary.boundary.profile["ds"].shape[0] < boundary_summary["ds"].shape[0]
    previous_profile = sol.summary.boundary.profile
    power_balance = sol.analysis.power_balance()

    assert sol.summary.boundary.profile is previous_profile
    assert np.allclose(boundary_summary["b_n"][:10], baseline["boundary_summary"]["bn_head"])
    assert np.isclose(np.sum(boundary_summary["ds"]), baseline["boundary_summary"]["ds_total"])
    assert np.isclose(power_balance["total_loss"], baseline["power_balance"]["total_loss"])
    assert np.isclose(power_balance["total_wall_loss"], baseline["power_balance"]["total_wall_loss"])


def test_boundary_summary_subset(manifest_path):
    scenarios = scenario_map(manifest_path)
    cfg = scenarios["power_balance_with_cooling"]
    require_scenario_data(cfg)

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

    default_summary = sol.analysis.boundary_summary()

    boundary_ids = np.unique(sol.raw.boundary_infos[0]["boundary_flags"])
    subset_summary = sol.analysis.boundary_summary(
        boundaries=[int(boundary_ids[0])],
        variables=["b_n", "neutral_flux"],
    )

    assert set(subset_summary.keys()) == {"time", "r", "z", "psi", "dl", "ds", "b_n", "neutral_flux"}
    assert subset_summary["b_n"].shape[0] < default_summary["b_n"].shape[0]


@pytest.fixture(scope="session")
def neutral_wall_case(project_root):
    """Read the optional neutral-wall test checkpoint from demos/data/test_fixtures.json.

    Set ``neutral_wall.solution_file`` and ``neutral_wall.reference_element`` relative to
    demos/data. Use a single-file checkpoint with an embedded mesh and a cryopump
    boundary that lacks saved pump power. The balance test also loads demos/data/atomic.
    """
    data_dir = project_root / "demos" / "data"
    config = data_dir / "test_fixtures.json"
    case = load_manifest(config).get("neutral_wall") if config.is_file() else None
    if case is None:
        pytest.skip("Set neutral_wall in demos/data/test_fixtures.json to run the neutral wall tests.")

    solution_file = data_dir / case["solution_file"]
    return {
        "id": "neutral_wall",
        "solution_path": f"{solution_file.parent}/",
        "solution_base": solution_file.stem,
        "n_partitions": 1,
        "reference_element": data_dir / case["reference_element"],
    }


def _load_neutral_wall_solution(case, *, with_atomic_setup=False):
    require_scenario_data({**case, "with_atomic_setup": with_atomic_setup})
    sol = load_solution(case["solution_path"], case["solution_base"], n_partitions=case["n_partitions"])
    sol.mesh.metadata.reference_element = load_reference_element(case["reference_element"])
    if with_atomic_setup:
        sol.additional_parameters.set_atomic(generate_baselines._make_atomic_params("none"))
    return sol


def _wall_boundary_tags(solution, *condition_codes):
    tags = np.unique(solution.raw.boundary_infos[0]["boundary_flags"])
    codes = boundary_ops._boundary_condition_codes(solution, tags)
    return tags[np.isin(codes, condition_codes)]


def test_boundary_summary_neutral_wall_balance(neutral_wall_case):
    sol = _load_neutral_wall_solution(neutral_wall_case, with_atomic_setup=True)
    boundaries = _wall_boundary_tags(sol, 50, 55, 56)
    assert boundaries.size > 0

    summary = sol.analysis.boundary_summary(
        boundaries=boundaries,
        cryopump_power=10.0,
        variables=[
            "boundary_flag",
            "boundary_condition_code",
            "gamma_parallel_wall",
            "gamma_perp_wall",
            "gamma_pinch_wall",
            "gamma_puff_wall",
            "gamma_pump_wall",
            "neutral_diff_flux",
            "neutral_pgrad_flux",
            "neutral_conv_flux",
            "neutral_flux",
            "neutral_numerical_flux",
            "neutral_wall_balance",
        ],
    )

    assert set(np.unique(summary["boundary_flag"])) == set(boundaries)
    assert set(np.unique(summary["boundary_condition_code"])) <= {50, 55, 56}
    assert np.allclose(
        summary["neutral_flux"],
        summary["neutral_diff_flux"] + summary["neutral_pgrad_flux"] + summary["neutral_conv_flux"],
    )
    assert np.allclose(
        summary["neutral_wall_balance"],
        summary["gamma_parallel_wall"]
        - summary["gamma_perp_wall"]
        - summary["gamma_pinch_wall"]
        - summary["neutral_flux"]
        + summary["gamma_puff_wall"]
        - summary["gamma_pump_wall"]
        + summary["neutral_numerical_flux"],
    )

    for key in (
        "gamma_parallel_wall",
        "gamma_perp_wall",
        "gamma_pinch_wall",
        "gamma_puff_wall",
        "gamma_pump_wall",
        "neutral_diff_flux",
        "neutral_pgrad_flux",
        "neutral_conv_flux",
        "neutral_flux",
        "neutral_numerical_flux",
        "neutral_wall_balance",
    ):
        assert np.all(np.isfinite(summary[key]))


def test_boundary_summary_requires_cryopump_override(neutral_wall_case):
    sol = _load_neutral_wall_solution(neutral_wall_case)
    pump_boundaries = _wall_boundary_tags(sol, 55)
    assert pump_boundaries.size > 0

    with pytest.raises(ValueError, match="Cryopump power is not saved"):
        sol.analysis.boundary_summary(
            boundaries=pump_boundaries,
            variables=["gamma_pump_wall"],
        )
