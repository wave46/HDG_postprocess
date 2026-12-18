import numpy as np
import pytest

from hdg_postprocess.HDG_solution import HDGsolution
from hdg_postprocess.core.solution import transport_1d_postprocess as transport_1d_ops


def _make_transport_solution(raw_transport_1d=None):
    parameters = {
        "Neq": np.array([1]),
        "Ndim": np.array([1]),
        "physics": {
            "physical_variable_names": [b"rho"],
            "conservative_variable_names": [b"rho", b"Gamma", b"nEi", b"nEe", b"rhon"],
            "diff_n": np.array([10.0]),
            "diff_u": np.array([20.0]),
            "diff_e": np.array([30.0]),
            "diff_ee": np.array([40.0]),
            "Mref": np.array([2.0]),
        },
        "adimensionalization": {
            "specific_energy_density_scale": 1.0,
            "time_scale": 1.0,
            "mass_scale": 1.0,
            "length_scale": 2.0,
            "diffusion_scale": 8.0,
            "speed_scale": 4.0,
            "density_scale": 5.0,
            "temperature_scale": 7.0,
            "charge_scale": 3.0,
        },
    }

    return HDGsolution(
        raw_solutions=[np.zeros((1, 1))],
        raw_solutions_skeleton=[np.zeros((1, 1))],
        raw_gradients=[np.zeros((1, 1))],
        raw_equilibriums=[{}],
        raw_solution_boundary_infos=[{}],
        parameters=parameters,
        n_partitions=1,
        mesh=object(),
        raw_transport_1d=raw_transport_1d,
    )


def _transport_payload():
    return [{
        "profiles": {
            "rho_grid": np.array([0.0, 0.25, 0.5, 0.75]),
            "shell_weight": np.arange(4.0),
            "U_fs": np.array(
                [
                    [2.0, 1.0, 10.0, 12.0, 8.0],
                    [4.0, 2.0, 16.0, 18.0, 14.0],
                    [5.0, 1.0, 20.0, 22.0, 17.0],
                    [6.0, 3.0, 26.0, 24.0, 18.0],
                ]
            ),
            "Q_rad_fs": np.array(
                [
                    [0.4, 0.1, 0.5, 0.6, 0.7],
                    [0.5, 0.2, 0.6, 0.8, 0.9],
                    [0.2, 0.1, 0.4, 0.7, 0.6],
                    [0.3, 0.2, 0.5, 0.9, 0.8],
                ]
            ),
        },
        "coefficients": {
            "chi_i_fs": np.linspace(1.0, 2.0, 4),
            "chi_e_fs": np.linspace(2.0, 3.0, 4),
            "d_fs": np.linspace(3.0, 4.0, 4),
            "nu_mom_fs": np.linspace(4.0, 5.0, 4),
            "vpinch_fs": np.linspace(-1.0, -2.0, 4),
        },
        "params": {
            "rho_edge": np.array([0.99]),
            "rho_diffusion_model_max": np.array([0.6]),
            "rho_blend_width": np.array([0.2]),
            "diff_n_min": np.array([2.5]),
            "diff_u_min": np.array([4.5]),
            "diff_e_min": np.array([1.5]),
            "diff_ee_min": np.array([2.0]),
            "rho_pinch_axis_width": np.array([0.2]),
            "rho_pinch_model_max": np.array([0.7]),
            "rho_pinch_edge_width": np.array([0.1]),
        },
    }]


def test_transport_1d_facade_profiles_and_derivations():
    sol = _make_transport_solution(_transport_payload())

    assert sol.transport_1d.available is True
    assert sol.transport_1d.rho_grid.shape == (4,)
    assert sol.transport_1d.shell_weight.shape == (4,)
    assert sol.transport_1d.U_fs.shape == (4, 5)
    assert sol.transport_1d.Q_rad_fs.shape == (4, 5)
    assert sol.transport_1d.Q_fs is None
    assert sol.transport_1d.chi_i_fs.shape == (4,)
    assert sol.transport_1d.chi_e_fs.shape == (4,)
    assert sol.transport_1d.d_fs.shape == (4,)
    assert sol.transport_1d.nu_mom_fs.shape == (4,)
    assert sol.transport_1d.vpinch_fs.shape == (4,)
    assert sol.transport_1d.params["rho_edge"].shape == (1,)
    assert sol.transport_1d.profiles.rho_grid.shape == (4,)
    assert sol.transport_1d.coefficients.d_fs.shape == (4,)
    assert sol.transport_1d.params.get("rho_edge").shape == (1,)
    assert sol.transport_1d.coefficient_names == ("chi_i_fs", "chi_e_fs", "d_fs", "nu_mom_fs", "vpinch_fs")
    assert sol.transport_1d.derived_names == ("ne_fs", "te_fs", "ti_fs", "pe_fs", "pi_fs", "dte_dr_fs", "dpe_dr_fs")

    raw = sol.transport_1d.raw_profiles(dimensional=False)
    assert np.allclose(raw["d_fs"], np.linspace(3.0, 4.0, 4))

    raw_dim = sol.transport_1d.raw_profiles(dimensional=True)
    assert np.allclose(raw_dim["d_fs"], np.linspace(24.0, 32.0, 4))
    assert np.allclose(raw_dim["vpinch_fs"], np.linspace(-4.0, -8.0, 4))

    effective = sol.transport_1d.effective_profiles(dimensional=False)
    assert np.allclose(effective["d_fs"], np.array([2.5, 3.333333333333333, 6.833333333333333, 10.0]))
    assert np.allclose(effective["vpinch_fs"], np.array([0.0, -1.3333333333333333, -1.6666666666666665, 0.0]))

    effective_dim = sol.transport_1d.effective_profiles(dimensional=True)
    assert np.allclose(effective_dim["d_fs"], np.array([20.0, 26.666666666666664, 54.666666666666664, 80.0]))
    assert np.allclose(effective_dim["vpinch_fs"], np.array([0.0, -5.333333333333333, -6.666666666666666, 0.0]))
    assert np.allclose(sol.transport_1d.profile("d_fs"), effective_dim["d_fs"])
    assert np.allclose(sol.transport_1d.coefficient_profiles(effective=False, dimensional=False)["d_fs"], raw["d_fs"])
    assert np.allclose(sol.transport_1d.coefficient_profiles(effective=True, dimensional=True)["d_fs"], effective_dim["d_fs"])

    derived = sol.transport_1d.derived_profiles(dimensional=False)
    assert np.allclose(derived["ne_fs"], np.array([2.0, 4.0, 5.0, 6.0]))
    assert np.allclose(derived["te_fs"], np.array([2.0, 1.5, 1.4666666666666666, 1.3333333333333333]))
    assert np.allclose(derived["ti_fs"], np.array([1.625, 1.2916666666666667, 1.3266666666666667, 1.4027777777777777]))
    assert np.allclose(derived["pe_fs"], np.array([4.0, 6.0, 7.333333333333333, 8.0]))
    assert np.allclose(derived["pi_fs"], np.array([3.25, 5.166666666666667, 6.633333333333334, 8.416666666666666]))
    assert np.allclose(derived["dpe_dr_fs"], np.array([0.2, 0.26666666666666666, 0.2333333333333333, 0.3]))
    assert np.allclose(derived["dte_dr_fs"], np.array([-0.3, -0.12083333333333332, -0.011999999999999992, -0.016666666666666663]))

    derived_dim = sol.transport_1d.derived_profiles(dimensional=True)
    assert np.allclose(derived_dim["ne_fs"], derived["ne_fs"] * 5.0)
    assert np.allclose(derived_dim["te_fs"], derived["te_fs"] * 7.0)
    assert np.allclose(derived_dim["dte_dr_fs"], derived["dte_dr_fs"] * 3.5)
    charge_scale = sol.parameters["adimensionalization"]["charge_scale"]
    np.testing.assert_allclose(
        derived_dim["pe_fs"], derived_dim["ne_fs"] * derived_dim["te_fs"] * charge_scale,
    )
    np.testing.assert_allclose(
        derived_dim["pi_fs"], derived_dim["ne_fs"] * derived_dim["ti_fs"] * charge_scale,
    )
    pressure_gradient_scale = 5.0 * 7.0 * charge_scale / 2.0
    np.testing.assert_allclose(derived_dim["dpe_dr_fs"], derived["dpe_dr_fs"] * pressure_gradient_scale)


@pytest.mark.parametrize("view", ["simple", "full", "gauss"])
def test_transport_1d_projection_evaluates_local_rho(monkeypatch, view):
    sol = _make_transport_solution(_transport_payload())
    rho = np.array([[.25, .5, 1.2]])
    monkeypatch.setattr(transport_1d_ops, "transport_rho_field", lambda solution, **kw: rho)
    projected = sol.transport_1d.coefficient_profiles(view=view, dimensional=False)
    np.testing.assert_allclose(projected["rho"], rho)
    np.testing.assert_allclose(projected["d_fs"], [[10/3, 41/6, 10]])
    np.testing.assert_allclose(projected["vpinch_fs"], [[-4/3, -5/3, 0]])
    np.testing.assert_array_equal(projected["rho_grid"], sol.transport_1d.rho_grid)


def test_transport_1d_unavailable_solution_fails_cleanly():
    sol = _make_transport_solution(None)

    assert sol.transport_1d.available is False
    assert not sol.transport_1d.profiles
    assert sol.transport_1d.rho_grid is None
    assert sol.transport_1d.get("d_fs") is None

    with pytest.raises(ValueError, match="rho_grid"):
        sol.transport_1d.raw_profiles()


def test_transport_1d_rejects_unsupported_view():
    sol = _make_transport_solution(_transport_payload())

    with pytest.raises(ValueError, match="Unsupported transport projection view"):
        sol.transport_1d.coefficient_profiles(view="node")


def _shaped_solution():
    sol = _make_transport_solution(_transport_payload())
    sol.raw.transport_1d[0]["params"].update({
        "transport_region_policy": np.array([b"core_only"]),
        "band_equations": [1, 3, 0, 0], "band_diff": [.1, .2, .3, .4],
        "band_rho": [.98, .99, 1., 1.01, 1.02],
        "band_coordinate": "omp_distance",  # Use resolved rho, never reinterpret metre inputs.
        "band_center": 0., "band_width": .004,
        "far_sol_min": [50., 0., 10., 80.],
        "far_sol_rho": [1.15, 1.20], "far_sol_pfr_rho": [.95, 1.-.2/3],
    })
    return sol


def test_band_shoulders_and_far_minimum_beyond_saved_grid():
    sol = _shaped_solution()
    rho = np.array([.98, .985, .99, 1., 1.01, 1.015, 1.02, 1.15, 1.1625, 1.2])
    result = sol.transport_1d.coefficient_profiles(rho=rho, dimensional=False)
    np.testing.assert_allclose(result["d_fs"], [10, 5.05, .1, .1, .1, 5.05, 10, 10, 16.25, 50])
    np.testing.assert_allclose(result["chi_i_fs"][[2, 3, 4]], .3)  # Band can go below a BGB floor.
    np.testing.assert_allclose(result["chi_i_fs"][-1], 30)  # Far minimum never lowers background.
    np.testing.assert_allclose(result["nu_mom_fs"], 20)  # Unselected band and zero far target.
    np.testing.assert_allclose(result["vpinch_fs"], 0)
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=rho), result["d_fs"] * 8)
    np.testing.assert_array_equal(result["rho_grid"], rho)
    assert sol.transport_1d.rho_grid.size == 4  # Reading never mutates the saved grid.


def test_far_minimum_follows_band_and_excludes_core():
    sol = _shaped_solution()
    params = sol.raw.transport_1d[0]["params"]
    params["band_rho"] = [1.10, 1.125, 1.175, 1.225, 1.25]
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=[1.175], dimensional=False), [25.05])
    core = sol.transport_1d.effective_profiles(rho=[.94], dimensional=False)
    pfr = sol.transport_1d.effective_profiles(rho=[.94], region="private_flux", dimensional=False)
    np.testing.assert_allclose(core["d_fs"], 10)
    np.testing.assert_allclose(pfr["d_fs"], 35.92)  # Cubic weight at t=.6 is .648.


@pytest.mark.parametrize("policy,expected", [
    ("legacy_all_regions", [2.5, 2.5, 2.5]),
    ("core_and_main_sol", [2.5, 10., 2.5]),
    ("core_only", [2.5, 10., 10.]),
])
def test_topology_policies_and_pinch_selection(policy, expected):
    sol = _make_transport_solution(_transport_payload())
    root = sol.raw.transport_1d[0]
    root["coefficients"]["d_fs"] = np.full(4, 2.)
    root["params"].update(transport_region_policy=np.array([policy.encode()]), rho_diffusion_model_max=2.,
                          rho_pinch_model_max=2.)
    for region, rho, value in zip(["core", "private_flux", "main_sol"], [.5, .5, 1.1], expected):
        result = sol.transport_1d.effective_profiles(rho=[rho], region=region, dimensional=False)
        np.testing.assert_allclose(result["d_fs"], value)
        assert bool(result["vpinch_fs"][0] != 0) == (value == 2.5)
    root["params"]["pinch_equations"] = [0, 0, 0, 0]
    np.testing.assert_array_equal(sol.transport_1d.profile("vpinch_fs", rho=[.5]), [0.])


def test_raw_interpolation_precedes_floor_and_imported_background():
    sol = _make_transport_solution(_transport_payload())
    root = sol.raw.transport_1d[0]
    root["profiles"]["rho_grid"] = [0., 1.]
    root["coefficients"] = {"d_fs": [1., 9.]}
    root["params"].update(diff_n_min=5., rho_diffusion_model_max=1., rho_blend_width=0.)
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=[.5], dimensional=False), [5.])
    sol.parameters["switches"] = {"import_diffusion_1D": [1]}
    sol.parameters["physics"].update(rho_1D=[0., 1.], diff_n_1D=[1., 3.])
    root["params"].update(rho_diffusion_model_max=.6, rho_blend_width=.2, transport_region_policy="core_only")
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=[.5], dimensional=False), [8.5])
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=[.5], region="private_flux", dimensional=False), [12.])
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=[1.2], dimensional=False), [13.-2e-10])
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=[.5], effective=False, dimensional=False), [5.])


@pytest.mark.parametrize("operation,expected", [
    ("add", [12., 13., 14.]), ("replace", [2., 3., 4.]),
])
def test_prescribed_transport_uses_table_at_axis_and_beyond_edge(operation, expected):
    sol = _make_transport_solution([{
        "profiles": {"rho_grid": [0., 1.]},
        "coefficients": {"d_fs": [2., 4.], "vpinch_fs": [0., 0.]},
        "params": {"transport_model": [b"prescribed"], "profile_operation": [operation.encode()],
                   "transport_region_policy": [b"legacy_all_regions"],
                   "diff_n_min": 5., "rho_diffusion_model_max": .6, "rho_blend_width": .2},
    }])
    rho = [0., .5, 1.2]
    result = sol.transport_1d.effective_profiles(rho=rho, dimensional=False)
    np.testing.assert_allclose(result["d_fs"], expected)
    np.testing.assert_array_equal(result["vpinch_fs"], [0., 0., 0.])
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=rho), np.asarray(expected) * 8.)
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=rho, effective=False, dimensional=False),
                               [2., 3., 4.])
    sol.raw.transport_1d[0]["params"]["transport_region_policy"] = "core_only"
    np.testing.assert_allclose(sol.transport_1d.profile("d_fs", rho=rho, region="private_flux",
                                                      dimensional=False), [10., 10., 10.])


@pytest.mark.parametrize("view", ["simple", "full"])
def test_mesh_projection_uses_saved_rho_and_region_ids(view):
    sol = _shaped_solution()
    sol.metadata.flags.combined_simple_solution = True
    sol.metadata.flags.combined_to_full = True
    eq = sol.views.simple.equilibrium if view == "simple" else sol.views.glob.equilibrium
    eq.rho_pol_norm = np.array([1., .94, .94, 1.2, 1.2])
    eq.topology_region = np.array([11, 11, 33, 22, 0])
    eq.poloidal_flux = np.full(5, .25)  # Saved rho takes priority over sqrt(interpolated psi).
    sol.raw.equilibriums[0]["topology_ids"] = {"core": [11], "main_sol": [22], "private_flux": [33]}
    result = sol.transport_1d.coefficient_profiles(view=view, dimensional=False)
    np.testing.assert_allclose(result["d_fs"], [.1, 10, 35.92, 50, 10])
    np.testing.assert_array_equal(result["rho"], eq.rho_pol_norm)
    np.testing.assert_allclose(sol.transport_1d.project("d_fs", view=view, dimensional=False), result["d_fs"])
    raw = sol.transport_1d.coefficient_profiles(view=view, effective=False, dimensional=False)
    np.testing.assert_allclose(raw["d_fs"], 4.)


def test_gauss_topology_uses_contour_instead_of_interpolating_labels(monkeypatch):
    from types import SimpleNamespace as NS
    sol = _shaped_solution()
    sol._mesh = NS(global_state=NS(vertices=np.array([[0., 0.], [2., 0.], [4., 0.]]),
                                 connectivity=np.array([[0, 1], [1, 2]])),
                  metadata=NS(reference_element={"N": np.array([[.75, .25]])}))
    sol.raw.equilibriums[0]["heat_geometry"] = {"lcfs_contour": np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])}
    monkeypatch.setattr(transport_1d_ops, "transport_rho_field", lambda solution, **kw: np.array([[.94], [.94]]))
    result = sol.transport_1d.coefficient_profiles(view="gauss", dimensional=False)
    np.testing.assert_allclose(result["d_fs"], [[10], [35.92]])


def test_missing_topology_is_only_allowed_for_unshaped_legacy_policy():
    sol = _make_transport_solution(_transport_payload())
    sol.metadata.flags.combined_simple_solution = True
    sol.views.simple.equilibrium.poloidal_flux = np.array([.94**2])
    np.testing.assert_allclose(sol.transport_1d.project("d_fs", dimensional=False), [10.])
    sol.raw.transport_1d[0]["params"]["transport_region_policy"] = "core_only"
    with pytest.raises(ValueError, match="saved topology_region"):
        sol.transport_1d.project("d_fs")
    sol.raw.transport_1d[0]["params"]["transport_region_policy"] = "bad_policy"
    with pytest.raises(ValueError, match="Unknown transport_region_policy"):
        sol.transport_1d.effective_profiles()
    with pytest.raises(ValueError, match="region must be"):
        sol.transport_1d.effective_profiles(region="bad_region")
    with pytest.raises(ValueError, match="mesh views use local geometry"):
        sol.transport_1d.coefficient_profiles(view="simple", rho=[1.])


def test_saved_geometry_reassembly_ignores_ghost_elements():
    from types import SimpleNamespace as NS
    sol = _make_transport_solution(_transport_payload())
    sol._n_partitions = 2
    sol.parameters["switches"] = {"ohmicsrc": [0]}
    sol._mesh = NS(metadata=NS(flags=NS(combined_to_full=True)),
                  global_state=NS(n_elements=2, connectivity=np.array([[0, 1], [1, 2]]), vertices=np.zeros((3, 2))),
                  mesh_parameters={"nodes_per_element": 2},
                  raw=NS(connectivity=[np.array([[0, 1], [1, 2]]), np.array([[1, 2], [0, 1]])],
                         ghost_elements=[np.array([0, 1]), np.array([0, 1])],
                         rest_mesh_data=[{"loc2glob_el": np.array([0, 1])}, {"loc2glob_el": np.array([1, 0])}]))
    sol.raw.solutions = [np.zeros((4, 1)), np.zeros((4, 1))]
    sol.raw.gradients = [np.zeros((4, 1)), np.zeros((4, 1))]
    sol.raw.equilibriums = [{"magnetic_field": np.tile([0., 0., 1.], (3, 1)),
                            "rho_pol_norm": rho, "topology_region": region}
                           for rho, region in [([.94, .94, 9], [1, 3, 0]), ([8, .94, 1.2], [0, 3, 2])]]
    sol.assembly.full()
    np.testing.assert_allclose(sol.views.glob.equilibrium.rho_pol_norm, [[.94, .94], [.94, 1.2]])
    np.testing.assert_array_equal(sol.views.glob.equilibrium.topology_region, [[1, 3], [3, 2]])
    sol.assembly.simple()
    np.testing.assert_allclose(sol.transport_1d.rho(), [.94, .94, 1.2])
    np.testing.assert_array_equal(sol.views.simple.equilibrium.topology_region, [1, 3, 2])
