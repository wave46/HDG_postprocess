import numpy as np
import scipy.io

from hdg_postprocess.formats import load_from_file
from hdg_postprocess.routines.neutrals import calculate_neutral_perp_flux_wall_cons

from helpers import generate_baselines, load_baseline, require_scenario_data, scenario_map


def test_neutral_wall_flux_uses_vertical_magnetic_field():
    # Resolving the gradient (1, 4) against B = (1, 2, 2) leaves a vertical component of 2.
    # A purely vertical field removes all vertical flux, and a toroidal field removes none.
    flux = calculate_neutral_perp_flux_wall_cons(
        solutions=np.ones((1, 3, 1)),
        gradients=np.broadcast_to([1.0, 4.0], (1, 3, 1, 2)),
        dnn_parameters={"const": True, "dnn_max": 3.0},
        atomic_parameters={},
        Br=np.array([[1.0, 0.0, 0.0]]),
        Bz=np.array([[2.0, 1.0, 0.0]]),
        Bt=np.array([[2.0, 0.0, 1.0]]),
        n=np.broadcast_to([0.0, 1.0], (1, 3, 2)),
        n0=1.0, L0=1.0, charge=1.0, m_i=1.0, T0=1.0, Mref=1.0, t0=1.0,
        cons_idx={b"rhon": 0},
    )
    np.testing.assert_allclose(flux, [[6.0, 0.0, 12.0]])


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


def test_solution_neutrals_surface(manifest_path, baselines_dir):
    scenarios = scenario_map(manifest_path)
    cfg = scenarios["embedded_k_model"]
    require_scenario_data(cfg)
    baseline = load_baseline(baselines_dir, "embedded_k_model")

    sol = load_from_file.load_HDG_solution_from_file(
        cfg["solution_path"],
        cfg["solution_base"],
        cfg.get("mesh_path"),
        cfg.get("mesh_base"),
        cfg["n_partitions"],
    )
    sol.mesh.metadata.reference_element = _load_reference_element(cfg["reference_element"])
    sol.additional_parameters.set_atomic(generate_baselines._make_atomic_params("none"))
    sol.additional_parameters.set_neutral_diffusion(
        generate_baselines._make_dnn_params(),
        sol.parameters["adimensionalization"],
    )

    sol.neutrals.dnn("simple")
    sol.neutrals.dnn("simple", with_nn_collision=True)
    sol.neutrals.mfp("simple")

    assert sol.views.simple.derived.dnn.shape[0] == baseline["mesh"]["nvertices_glob"]
    assert sol.views.glob.derived.dnn_with_nn_collision.shape[:2] == sol.views.glob.solution.conservative.shape[:2]
    assert sol.views.simple.derived.dnn_with_nn_collision.shape == sol.views.simple.derived.dnn.shape
    assert sol.views.simple.derived.mfp.shape[0] == baseline["mesh"]["nvertices_glob"]
    assert np.isfinite(sol.views.simple.derived.dnn).all()
    assert np.isfinite(sol.views.simple.derived.mfp).all()
