"""Saved-model heat physics, including topology and cap/limiter ordering."""
from types import SimpleNamespace
import numpy as np
import pytest

from hdg_postprocess.core.solution.heat_flux import parallel_heat_flux
from hdg_postprocess.io.loaders import _extract_solution_partition
from hdg_postprocess.routines import plasma


@pytest.fixture
def case():
    idx = {b'rho': 0, b'Gamma': 1, b'nEi': 2, b'nEe': 3}
    ad = dict(mass_scale=3.35e-27, density_scale=1e19, speed_scale=13835.5167,
              temperature_scale=50., length_scale=.001901, charge_scale=1.602176634e-19)
    p = dict(Mref=1., epn=2.5, diff_pari=3e5, diff_pare=1e7,
             T_fluxlim_maxi=3000., T_fluxlim_maxe=3000., c_fli=.6, c_fle=.3,
             core_heat_conduction_mode=b'off')
    sol = SimpleNamespace(parameters=dict(physics=p, adimensionalization=ad, switches=dict(flux_limiter=1)),
                          metadata=SimpleNamespace(indices=SimpleNamespace(conservative=idx),
                              cache=SimpleNamespace(core_heat_geometry=dict(rho=np.array([0., .9995]),
                                  length_m=np.array([10., 100.]), epsilon=np.array([0., .3])))),
                          raw=SimpleNamespace(equilibriums=[dict(heat_geometry=dict(
                              lcfs_contour=np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.], [-1., -1.]])))]))
    # Identical states/gradients: closed core first, open/PFR second.
    state = np.array([[2., .4, 6.04, 6.], [2., .4, 6.04, 6.]])
    grad = np.zeros((2, 4, 2)); grad[:, 2:, 0] = 6.
    field = np.array([[1., 0., 0.], [1., 0., 0.]])
    xy = np.array([[0., 0.], [0., -2.]])
    return sol, state, grad, field, xy


def flux(case, species='e', **kwargs):
    sol, state, grad, field, xy = case
    return parallel_heat_flux(sol, state, grad, field, species, coordinates=xy,
                              psi=np.array([.25, .25]), **kwargs)


@pytest.mark.parametrize('species', ['i', 'e'])
def test_open_saturation_closed_exclusion_and_sign(case, species):
    sol, state, gradient, field, xy = case
    cond, conv = flux(case, species)
    classical, conv0 = flux(case, species, classical=True)
    ad = sol.parameters['adimensionalization']; p = sol.parameters['physics']
    scale = ad['mass_scale']*ad['density_scale']*ad['speed_scale']**3
    # T_ad=2; grad_parallel(T_ad)=2 (solver coordinates), n_ad=2.
    reference_ad = -p['diff_par'+species]*2**2.5*2
    fs_ad = 2*2**1.5*(1. if species == 'i' else np.sqrt(3.35e-27/9.109e-31))
    expected = reference_ad/(1+abs(reference_ad)/(p['c_fl'+species]*fs_ad))
    np.testing.assert_allclose(classical, reference_ad*scale)
    np.testing.assert_allclose(cond, np.array([reference_ad, expected])*scale)
    np.testing.assert_array_equal(conv, conv0)
    gradient *= -1
    np.testing.assert_allclose(flux(case, species)[0], -cond)
    sol.parameters['switches']['flux_limiter'] = 0
    np.testing.assert_allclose(flux(case, species)[0], -classical)


@pytest.mark.parametrize('species', ['i', 'e'])
def test_core_factor_precedes_cap_and_no_free_streaming(case, species):
    sol, *_ = case; p = sol.parameters['physics']; ad = sol.parameters['adimensionalization']
    p['core_heat_conduction_mode'] = b'mean_free_path'
    p['T_fluxlim_max'+species] = 1.
    q, _ = flux(case, species)
    length = np.interp(.5, [0., .9995], [10., 100.])
    factor = 1/(1+7.5e16*100.**2/(2e19*length))
    scale = ad['mass_scale']*ad['density_scale']*ad['speed_scale']**3
    np.testing.assert_allclose(q[0], -p['diff_par'+species]*min(2**2.5*factor, 1.)*2*scale)
    sol.parameters['switches']['testcase'] = 2
    np.testing.assert_allclose(flux(case, species)[0][0], -p['diff_par'+species]*2**2.5*factor*2*scale)


@pytest.mark.parametrize('species', ['i', 'e'])
def test_saved_cap_epn_and_legacy_cap(case, species):
    sol, *_ = case; p = sol.parameters['physics']; ad = sol.parameters['adimensionalization']
    sol.parameters['switches']['flux_limiter'] = 0
    p['epn'] = 1.; p['T_fluxlim_max'+species] = .5
    scale = ad['mass_scale']*ad['density_scale']*ad['speed_scale']**3
    np.testing.assert_allclose(flux(case, species)[0], -p['diff_par'+species]*.5*2*scale)
    del p['T_fluxlim_max'+species]
    np.testing.assert_allclose(flux(case, species)[0], -p['diff_par'+species]*2*scale)


@pytest.mark.parametrize('species', ['i', 'e'])
def test_core_neoclassical_axis_is_finite(case, species):
    sol, *_ = case; sol.parameters['physics']['core_heat_conduction_mode'] = b'neoclassical'
    cond, _ = flux(case, species)
    assert np.isfinite(cond).all() and np.all(cond < 0)
    sol.metadata.cache.core_heat_geometry['epsilon'][:] = 0.
    assert np.isfinite(flux(case, species)[0]).all()


@pytest.mark.parametrize('species,expected', [('i', .6844114082399182), ('e', .896061644048489)])
def test_neoclassical_matches_compiled_solver_subroutine(species, expected):
    # Values from unmodified core_corrections.f90 compiled with gfortran.
    np.testing.assert_allclose(plasma.calculate_core_heat_conduction_factor('neoclassical', 100., 2e19, 55., .15, species),
                               expected, rtol=2e-15)


def test_missing_topology_fails_for_core_correction(case):
    sol, *_ = case; sol.raw.equilibriums[0].clear()
    sol.parameters['physics']['core_heat_conduction_mode'] = b'mean_free_path'
    with pytest.raises(ValueError, match='lcfs_contour'):
        flux(case)


@pytest.mark.parametrize('species', ['i', 'e'])
def test_batched_gradients_keep_element_gauss_order(case, species):
    sol, state, gradient, field, xy = case
    # Distinct Gauss gradients detect reversal as well as reshape errors.
    gradient[1] *= 3
    flat = flux(case, species)[0]
    q, _ = parallel_heat_flux(sol, state[None], gradient[None], field[None], species,
                             coordinates=xy[None], psi=np.array([[.25, .25]]))
    np.testing.assert_array_equal(q[0], flat)
    p = sol.parameters['physics']; ad = sol.parameters['adimensionalization']
    routine = getattr(plasma, f'calculate_grad_T{species}_par_cons')
    direct = routine(state[None], gradient[None], field[None,:,0], field[None,:,1], field[None,:,2],
                     ad['temperature_scale'], p['Mref'], ad['length_scale'], sol.metadata.indices.conservative)
    np.testing.assert_allclose(direct, [[2, 6]]*np.array(ad['temperature_scale']/ad['length_scale']))


def test_loader_preserves_lcfs_and_axis():
    raw = dict(solution=dict(u=np.ones(4), q=np.ones(8), u_tilde=np.ones(4)), mesh={},
               magnetic=dict(magnetic_field=np.ones((3, 4)), magnetic_psi=np.ones(4),
                             axis=np.array([1., 2.]), lcfs_contour=np.arange(10).reshape(2,5)))
    data = _extract_solution_partition(raw, dict(switches=dict(ohmicsrc=[0])))
    np.testing.assert_array_equal(data['equilibrium']['heat_geometry']['lcfs_contour'], raw['magnetic']['lcfs_contour'].T)


@pytest.mark.parametrize('species', ['i', 'e'])
@pytest.mark.parametrize('batched', [False, True])
def test_existing_conservative_heat_functions_preserve_classical_values(case, species, batched):
    """Exercise the original positional APIs, including caps, convection and order."""
    sol, state, gradient, field, _ = case
    gradient[1] *= -3
    ad = sol.parameters['adimensionalization']; p = sol.parameters['physics']
    idx = sol.metadata.indices.conservative
    shape = (1, 2) if batched else (2,)
    if batched:
        state, gradient, field = state[None], gradient[None], field[None]
    # T=100 eV; grad_ad(T)=2,-6; both temperatures exceed the 40 eV cap.
    conductive = (-.2*40**2.5*np.array([2., -6.])*ad['temperature_scale']/ad['length_scale']).reshape(shape)
    u = .2*ad['speed_scale']; n = 2*ad['density_scale']
    convective = 2.5*ad['charge_scale']*100*n*u
    if species == 'i':
        convective += .5*ad['mass_scale']*n*u**3
    name = 'ion' if species == 'i' else 'electron'
    cond = getattr(plasma, f'calculate_parallel_{name}_heat_flux_par_cond_cons')
    total = getattr(plasma, f'calculate_parallel_{name}_heat_flux_par_cons')
    args = [state, gradient, field[..., 0], field[..., 1], field[..., 2]]
    np.testing.assert_allclose(cond(*args, .2, 50., p['Mref'], ad['length_scale'], 40., idx), conductive,
                               rtol=2e-15)
    args += [ad['density_scale'], .2, 50., p['Mref'], ad['charge_scale']]
    if species == 'i':
        args.append(ad['mass_scale'])
    args += [ad['speed_scale'], ad['length_scale'], 40., idx]
    np.testing.assert_allclose(total(*args), conductive+convective, rtol=2e-15)


def test_array_conduction_cap_after_correction_and_saturation():
    # At T=4, raw kappa=32 exceeds the cap 2**2.5, but correction=.1
    # puts it below that cap. Applying correction after capping gives a wrong answer.
    q = plasma.calculate_parallel_heat_conduction(
        np.array([4., 4.]), np.array([2., -2.]), 3., 2., correction=.1,
        saturation_flux=np.array([np.inf, 4.]))
    np.testing.assert_allclose(q, [-19.2, 19.2/(1+19.2/4)])
    # The saved solver can request a floor without changing classical defaults.
    q = plasma.calculate_parallel_heat_conduction(np.array([0.]), np.array([2.]), 3., np.inf,
                                                  temperature_floor=.5)
    np.testing.assert_allclose(q, -6*.5**2.5)
