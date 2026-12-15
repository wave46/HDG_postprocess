import h5py
import numpy as np
import pytest

from hdg_postprocess.HDG_mesh import HDGmesh
from hdg_postprocess.HDG_solution import HDGsolution
from hdg_postprocess.api import configure_solution_setup
from hdg_postprocess.core.solution.neutral_flux_limiter import (
    check_saved_diagnostic_identities,
    compare_diagnostics_only_runs,
    neutral_diffusion_floor,
)
from hdg_postprocess.core.solution.neutrals import neutral_diffusion_parameters
from hdg_postprocess.routines.tools import double_softplus


def _parameters(
    neutral_flux_limiter_mode=b"diagnostics_only",
    diff_n=0.0,
    diff_nn_min=0.0,
    neutral_flux_limiter_gamma=1.0,
):
    physics = {
        "Mref": 1.0,
        "conservative_variable_names": [b"rho", b"Gamma", b"nEi", b"nEe", b"rhon"],
        "physical_variable_names": [b"rho", b"Ti"],
        "diff_n": diff_n,
        "neutral_flux_limiter_mode": neutral_flux_limiter_mode,
        "neutral_flux_limiter_eps": 0.0,
        "neutral_flux_limiter_fs_flux_min": 0.0,
        "neutral_flux_limiter_fs_fraction": 1.0,
    }
    if diff_nn_min is not None:
        physics["diff_nn_min"] = diff_nn_min
    if neutral_flux_limiter_gamma is not None:
        physics["neutral_flux_limiter_gamma"] = neutral_flux_limiter_gamma
    return {
        "Neq": np.array([5]),
        "Ndim": np.array([2]),
        "switches": {"ohmicsrc": np.array([0])},
        "time": {"Current_time": np.array([0.0])},
        "adimensionalization": {
            "charge_scale": 1.0,
            "density_scale": 1.0,
            "length_scale": 2.0,
            "mass_scale": 1.0,
            "specific_energy_density_scale": 1.0,
            "temperature_scale": 1.0,
            "time_scale": 2.0,
        },
        "physics": physics,
        "numerics": {},
    }


def _mesh():
    return HDGmesh(
        raw_vertices=[np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])],
        raw_connectivity=[np.array([[0, 1, 2], [2, 1, 3]])],
        raw_connectivity_boundary=[np.array([[0, 1], [2, 3]])],
        raw_mesh_numbers=[{"Nelems": 2, "Nextfaces": 2, "Nnodes": 4}],
        raw_boundary_flags=[],
        raw_ghost_elements=[],
        raw_ghost_faces=[],
        mesh_parameters={
            "Ndim": 2,
            "nodes_per_element": 3,
            "nodes_per_face": 2,
            "element_type": "triangle",
        },
        n_partitions=1,
    )


def _solution(
    with_diagnostics=True,
    neutral_flux_limiter_mode=b"diagnostics_only",
    diff_n=0.0,
    diff_nn_min=0.0,
    neutral_flux_limiter_gamma=1.0,
):
    u = np.zeros((2, 3, 5))
    u[:, :, 0] = 1.0
    u[:, :, 2] = 1.5
    u[:, :, 3] = 1.5
    u[:, :, 4] = np.array([[0.5, 1.0, 2.0], [2.0, 1.5, 0.25]])

    q = np.zeros((2, 3, 5, 2))
    q[:, :, 4, :] = np.array(
        [
            [[3.0, 4.0], [1.0, 0.0], [0.0, 2.0]],
            [[0.0, 1.0], [2.0, 0.0], [1.0, 1.0]],
        ]
    )

    dnn = np.full((2, 3), 2.0)
    gamma_unlim = dnn * np.linalg.norm(q[:, :, 4, :], axis=-1)
    gamma_max = u[:, :, 4]
    activation_ratio = gamma_unlim / gamma_max
    phi_raw = 1.0 / (1.0 + activation_ratio)
    floor = diff_nn_min if diff_nn_min is not None else 10.0 * diff_n
    phi = np.maximum(phi_raw, np.minimum(1.0, floor / dnn))
    diagnostics = {
        "Dnn": dnn,
        "Gamma_unlim": gamma_unlim,
        "Gamma_max": gamma_max,
        "activation_ratio": activation_ratio,
        "phi": phi,
        "D_eff": phi * dnn,
        "Gamma_lim": phi * gamma_unlim,
    }

    raw_diagnostics = [{key: value.reshape(-1) for key, value in diagnostics.items()}] if with_diagnostics else [{}]
    sol = HDGsolution(
        [u.reshape(-1)],
        [np.zeros((2 * 2 * 5,))],
        [q.reshape(-1)],
        [{"magnetic_field": np.ones((4, 3))}],
        [{}],
        _parameters(
            neutral_flux_limiter_mode=neutral_flux_limiter_mode,
            diff_n=diff_n,
            diff_nn_min=diff_nn_min,
            neutral_flux_limiter_gamma=neutral_flux_limiter_gamma,
        ),
        1,
        _mesh(),
        raw_neutral_flux_limiter_diagnostics=raw_diagnostics,
    )
    return sol, diagnostics


def test_neutral_flux_limiter_diagnostics_absent_is_backward_compatible():
    sol, _ = _solution(with_diagnostics=False)

    assert sol.neutral_flux_limiter_diagnostics == {}
    with pytest.raises(ValueError, match="does not contain"):
        sol.neutrals.limiter_diagnostic("Dnn")


def test_neutral_flux_limiter_diagnostics_are_reshaped_and_accessible():
    sol, diagnostics = _solution()

    assert sol.neutral_flux_limiter_diagnostics["Dnn"].shape == (2, 3)
    assert np.allclose(sol.neutrals.Dnn, diagnostics["Dnn"])
    assert np.allclose(sol.neutrals.neutral_phi, diagnostics["phi"])
    assert np.allclose(sol.neutrals.neutral_Deff, diagnostics["D_eff"])
    assert np.allclose(sol.neutrals.neutral_gamma_unlim, diagnostics["Gamma_unlim"])
    assert np.allclose(sol.neutrals.neutral_gamma_lim, diagnostics["Gamma_lim"])
    assert np.allclose(sol.neutrals.neutral_gamma_max, diagnostics["Gamma_max"])
    assert np.allclose(sol.neutrals.neutral_activation_ratio, diagnostics["activation_ratio"])


def test_neutral_flux_limiter_unique_node_average_uses_connectivity():
    sol, diagnostics = _solution()

    averaged = sol.neutrals.limiter_diagnostic("Dnn", view="node")

    assert averaged.shape == (4,)
    assert np.allclose(averaged, [2.0, 2.0, 2.0, 2.0])

    averaged_phi = sol.neutrals.limiter_diagnostic("phi", view="node")
    assert np.isclose(averaged_phi[1], 0.5 * (diagnostics["phi"][0, 1] + diagnostics["phi"][1, 1]))
    assert np.isclose(averaged_phi[2], 0.5 * (diagnostics["phi"][0, 2] + diagnostics["phi"][1, 0]))


def test_saved_neutral_flux_limiter_identity_checks_pass():
    sol, _ = _solution()

    report = check_saved_diagnostic_identities(sol, atol=1.0e-14, rtol=1.0e-14, strict=True)

    assert report["D_eff"]["passed"]
    assert report["Gamma_lim"]["passed"]
    assert report["D_eff_floor"]["passed"]
    assert report["phi_floor"]["passed"]


def test_neutral_flux_limiter_recomputed_phi_matches_saved_for_constant_dnn():
    sol, diagnostics = _solution()
    diffusion_scale = (
        sol.parameters["adimensionalization"]["length_scale"] ** 2
        / sol.parameters["adimensionalization"]["time_scale"]
    )
    neutral_diffusion = {
        "const": True,
        "dnn_soft": False,
        "dnn_max": 2.0 * diffusion_scale,
        "dnn_min": 0.0,
        "ti_soft": False,
        "ti_min": 1.0e-6,
    }

    report = sol.neutrals.verify_limiter_diagnostics(
        atomic_parameters={},
        neutral_diffusion_parameters=neutral_diffusion,
        atol=1.0e-14,
        rtol=1.0e-14,
        strict=True,
    )

    assert report["phi"]["passed"]
    assert np.allclose(sol.neutrals.recompute_limiter_diagnostics({}, neutral_diffusion)["phi"], diagnostics["phi"])


def test_neutral_flux_limiter_recompute_allows_lagged_flux_limiter_mode():
    sol, diagnostics = _solution(neutral_flux_limiter_mode=b"lagged_flux_limiter")
    diffusion_scale = (
        sol.parameters["adimensionalization"]["length_scale"] ** 2
        / sol.parameters["adimensionalization"]["time_scale"]
    )
    neutral_diffusion = {
        "const": True,
        "dnn_soft": False,
        "dnn_max": 2.0 * diffusion_scale,
        "dnn_min": 0.0,
        "ti_soft": False,
        "ti_min": 1.0e-6,
    }

    recomputed = sol.neutrals.recompute_limiter_diagnostics({}, neutral_diffusion)

    assert np.allclose(recomputed["phi"], diagnostics["phi"])


def test_neutral_flux_limiter_recompute_defaults_missing_gamma_to_one():
    sol, diagnostics = _solution(neutral_flux_limiter_gamma=None)
    diffusion_scale = (
        sol.parameters["adimensionalization"]["length_scale"] ** 2
        / sol.parameters["adimensionalization"]["time_scale"]
    )
    neutral_diffusion = {
        "const": True,
        "dnn_soft": False,
        "dnn_max": 2.0 * diffusion_scale,
        "dnn_min": 0.0,
        "ti_soft": False,
        "ti_min": 1.0e-6,
    }

    recomputed = sol.neutrals.recompute_limiter_diagnostics({}, neutral_diffusion)

    assert np.allclose(recomputed["phi"], diagnostics["phi"])


def test_neutral_flux_limiter_recompute_applies_diff_nn_min_floor():
    sol, diagnostics = _solution(diff_nn_min=0.2)
    diffusion_scale = (
        sol.parameters["adimensionalization"]["length_scale"] ** 2
        / sol.parameters["adimensionalization"]["time_scale"]
    )
    neutral_diffusion = {
        "const": True,
        "dnn_soft": False,
        "dnn_max": 2.0 * diffusion_scale,
        "dnn_min": 0.0,
        "ti_soft": False,
        "ti_min": 1.0e-6,
    }

    recomputed = sol.neutrals.recompute_limiter_diagnostics({}, neutral_diffusion)

    assert np.allclose(recomputed["diff_nn_min"], 0.2)
    assert np.all(recomputed["D_eff"] >= 0.2 - 1.0e-14)
    assert np.allclose(recomputed["phi"], diagnostics["phi"])
    assert np.any(recomputed["neutral_diffusion_floor_active"])


def test_neutral_flux_limiter_floor_falls_back_to_legacy_diff_n():
    sol, _ = _solution(diff_n=0.02, diff_nn_min=None)

    assert neutral_diffusion_floor(sol) == pytest.approx(0.2)


def test_saved_neutral_diffusion_limits_and_explicit_plotting_override():
    sol, _ = _solution(diff_n=0.03, diff_nn_min=0.2)
    sol.parameters["physics"]["diff_nn"] = 3.0
    params = neutral_diffusion_parameters(sol)

    assert sol.neutrals.diffusion_floor() == pytest.approx(0.2)
    assert params["dnn_min_adim"] == pytest.approx(0.2)
    assert params["dnn_max_adim"] == pytest.approx(3.0)
    assert params["dnn_min"] == pytest.approx(0.4)
    assert params["dnn_max"] == pytest.approx(6.0)

    configure_solution_setup(sol, neutral_diffusion=True)
    assert sol.additional_parameters.neutral_diffusion == params

    configure_solution_setup(sol, neutral_diffusion={**params, "dnn_min": 1.0})
    assert neutral_diffusion_parameters(sol)["dnn_min_adim"] == pytest.approx(0.5)
    assert sol.neutrals.limiter_diffusion_floor() == pytest.approx(0.2)


def test_overlapping_diffusion_smoothing_uses_the_upper_limit_first():
    raw = 0.91
    result = double_softplus(np.array([raw]), 1.0, 1.0, 0.01, 10)
    solver_value = 1.0 - 0.01 * np.log1p(np.exp((1.0 - raw) / 0.01))
    np.testing.assert_allclose(result, [solver_value])


def test_neutral_flux_limiter_recompute_rejects_off_mode():
    sol, _ = _solution(neutral_flux_limiter_mode=b"off")

    with pytest.raises(ValueError, match="Supported modes"):
        sol.neutrals.recompute_limiter_diagnostics({}, {"const": True, "dnn_max": 1.0})


def test_diagnostics_only_solution_comparison_reports_pass_and_fail(tmp_path):
    off = tmp_path / "off.h5"
    diag = tmp_path / "diag.h5"
    for path, offset in [(off, 0.0), (diag, 0.0)]:
        with h5py.File(path, "w") as h5:
            group = h5.create_group("solution")
            group.create_dataset("u", data=np.array([1.0, 2.0]) + offset)
            group.create_dataset("q", data=np.array([3.0, 4.0]) + offset)
            group.create_dataset("u_tilde", data=np.array([5.0, 6.0]) + offset)

    passed = compare_diagnostics_only_runs(off, diag, strict=True)
    assert passed["u"]["passed"]

    with h5py.File(diag, "r+") as h5:
        h5["solution/u"][1] = 2.1

    failed = compare_diagnostics_only_runs(off, diag, atol=1.0e-12, rtol=1.0e-12)
    assert not failed["u"]["passed"]
    with pytest.raises(AssertionError):
        compare_diagnostics_only_runs(off, diag, atol=1.0e-12, rtol=1.0e-12, strict=True)
