"""Parallel heat transport from the saved MHDG model (SI output).

Reuse native conservative-temperature/gradient and convective-flux routines.
The order matches heat_fluxes/{classical,core_corrections,free_streaming}.f90:
core correction -> saved conductivity ceiling -> open-field saturation.
Numerical stabilization is deliberately separate from physical transport.
"""
import numpy as np

from hdg_postprocess.routines import plasma


def core_mode(solution):
    mode = np.asarray(solution.parameters['physics'].get('core_heat_conduction_mode', 'off')).item()
    return mode.decode() if isinstance(mode, bytes) else mode


def core_mask(solution, coordinates):
    """Use the solver's saved LCFS polygon, including its distinction from PFR."""
    from matplotlib.path import Path
    geometry = solution.raw.equilibriums[0].get('heat_geometry', {})
    if 'lcfs_contour' not in geometry:
        if core_mode(solution) != 'off':
            raise ValueError('Core heat conduction requires the saved magnetic/lcfs_contour.')
        # Legacy outputs without topology used local saturation everywhere.
        return np.zeros(np.shape(coordinates)[:-1], dtype=bool)
    xy = np.asarray(coordinates)
    return Path(geometry['lcfs_contour']).contains_points(xy.reshape(-1, 2)).reshape(xy.shape[:-1])


def core_geometry(solution):
    """Reconstruct L=integral(B/Bp dl), epsilon=l_pol**2/(2*pi*integral(R dl)).

    Current H5 outputs save the LCFS, psi and B, but not the solver's circuit
    table. Native high-order plotting contours and exact B sampling provide an
    approximation to that table, cached per solution with explicit provenance.
    """
    cache = solution.metadata.cache
    if cache.core_heat_geometry is not None:
        return cache.core_heat_geometry
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.path import Path
    solution.fields.conservative('simple')
    xy = solution.mesh.global_state.vertices
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], solution.mesh.geometry.connectivity_big)
    psi = solution.views.simple.equilibrium.poloidal_flux
    geometry = solution.raw.equilibriums[0].get('heat_geometry', {})
    if 'axis' not in geometry:
        raise ValueError('Core heat geometry requires the saved magnetic/axis.')
    rho = np.r_[np.arange(.02, 1., .02), .99, .995, .997, .999, .9995]
    fig, ax = plt.subplots()
    try:
        contours = ax.tricontour(tri, psi, levels=rho**2).allsegs
    finally:
        plt.close(fig)
    lengths, epsilon = [], []
    for level, paths in zip(rho, contours):
        closed = [p for p in paths if len(p) > 3 and np.linalg.norm(p[0]-p[-1]) < 1e-8
                  and Path(p).contains_point(geometry['axis'])]
        if len(closed) != 1:
            raise ValueError(f'Expected one axis-connected closed contour at rho={level:g}.')
        path = closed[0]
        mid = .5*(path[:-1]+path[1:])
        field = solution.sample.line(mid[:, 0], mid[:, 1], ['br', 'bz', 'btor'])
        bp = np.hypot(field['br'], field['bz'])
        if np.any(~np.isfinite(bp) | (bp <= 0)):
            raise ValueError('Invalid poloidal field on a closed contour.')
        dl = np.linalg.norm(np.diff(path, axis=0), axis=1)
        lengths.append(np.sum(dl*np.sqrt(bp**2+field['btor']**2)/bp))
        epsilon.append(dl.sum()**2/(2*np.pi*np.sum(mid[:, 0]*dl)))
    lengths = np.asarray(lengths)
    axis_length = lengths[0]-rho[0]**2*np.diff(lengths[:2]).item()/np.diff(rho[:2]**2).item()
    cache.core_heat_geometry = dict(rho=np.r_[0., rho], length_m=np.r_[axis_length, lengths],
                                    epsilon=np.r_[0., epsilon],
                                    xpoint=np.asarray(geometry.get('lcfs_source_id', 2)).item() == 2,
                                    source='reconstructed from saved psi/B contours')
    return cache.core_heat_geometry


def convective_heat_flux(solution, state, species):
    ad = solution.parameters['adimensionalization']; p = solution.parameters['physics']
    idx = solution.metadata.indices.conservative
    if species not in ('i', 'e'):
        raise ValueError("species must be 'i' or 'e'.")
    suffix = 'ion' if species == 'i' else 'electron'
    args = [state, ad['density_scale'], ad['temperature_scale'], p['Mref'], ad['charge_scale']]
    if species == 'i':
        args.append(ad['mass_scale'])
    return getattr(plasma, f'calculate_parallel_{suffix}_heat_flux_par_conv_cons')(
        *args, ad['speed_scale'], idx)


def parallel_heat_flux(solution, state, gradient, field, species, *, coordinates=None,
                       psi=None, classical=False):
    """Return conductive and convective q_parallel [W/m2], signed along B.

    ``classical=True`` explicitly bypasses regional correction/saturation while
    retaining the saved cap. Older outputs missing cap/epn retain 50 eV/2.5.
    Inputs use native conservative units and the native view dimensions.
    """
    if species not in ('i', 'e'):
        raise ValueError("species must be 'i' or 'e'.")
    p = solution.parameters['physics']; ad = solution.parameters['adimensionalization']
    idx = solution.metadata.indices.conservative
    temperature = getattr(plasma, f'calculate_T{species}_cons')(state, ad['temperature_scale'], p['Mref'], idx)
    grad = getattr(plasma, f'calculate_grad_T{species}_par_cons')(
        state, gradient, field[..., 0], field[..., 1], field[..., 2],
        ad['temperature_scale'], p['Mref'], ad['length_scale'], idx)
    temp = temperature/ad['temperature_scale']
    energy = temp*1.5*p['Mref']
    correction = np.ones_like(temperature)
    core = np.zeros_like(temp, dtype=bool)
    limiter_on = bool(np.asarray(solution.parameters['switches'].get('flux_limiter', 0)).item())
    mode = core_mode(solution)
    if not classical and (mode != 'off' or limiter_on):
        if coordinates is None:
            raise ValueError('Coordinates are required for regional heat conduction.')
        core = core_mask(solution, coordinates)
        if mode != 'off' and np.any(core):
            if psi is None:
                raise ValueError('Normalized psi is required for core heat conduction.')
            geometry = core_geometry(solution)
            rho = np.sqrt(np.maximum(np.asarray(psi)[core], 0.))
            grid = geometry['rho']; table = geometry['length_m']
            length = np.interp(rho, grid, table)
            edge = rho > grid[-1]
            coordinate = (lambda r: -np.log(np.maximum(1-np.minimum(r, 1.)**2, 1e-14))
                          if geometry.get('xpoint', True) else np.minimum(r, 1.)**2)
            slope = np.diff(table[-2:])/np.diff(coordinate(grid[-2:]))
            length[edge] = table[-1]+slope.item()*(coordinate(rho[edge])-coordinate(grid[-1]))
            factor = plasma.calculate_core_heat_conduction_factor(mode, np.maximum(temperature[core], 1e-20),
                                  state[..., idx[b'rho']][core]*ad['density_scale'], length,
                                  np.interp(rho, grid, geometry['epsilon']), species)
            correction[core] = np.where(energy[core] > 1e-20, factor, 1.)
    cap = p.get('T_fluxlim_max'+species, 50/ad['temperature_scale'])*ad['temperature_scale']
    if np.asarray(solution.parameters['switches'].get('testcase', 0)).item() == 2:
        cap = np.inf
    scale = ad['mass_scale']*ad['density_scale']*ad['speed_scale']**3
    exponent = p.get('epn', 2.5)
    coefficient = p['diff_par'+species]*scale*ad['length_scale']/ad['temperature_scale']**(exponent+1)
    saturation_flux = None
    if limiter_on and not classical:
        qfs = state[..., idx[b'rho']]*(p['Mref']*np.maximum(temp, 1e-5/ad['temperature_scale']))**1.5
        if species == 'e':
            qfs *= np.sqrt(3.35e-27/9.109e-31)  # solver ion_mass_si/electron_mass_si
        saturation_flux = np.where(core, np.inf, p['c_fl'+species]*np.maximum(np.abs(qfs), 1e-10)*scale)
    conduction = plasma.calculate_parallel_heat_conduction(
        temperature, grad, coefficient, cap, exponent=exponent, correction=correction,
        saturation_flux=saturation_flux, temperature_floor=1e-20/(1.5*p['Mref'])*ad['temperature_scale'])
    return conduction, convective_heat_flux(solution, state, species)


def heat_flux_view(solution, view='full', *, species='e', component='total', skeleton=False, classical=False):
    """Native full/simple/Gauss/boundary-Gauss physical parallel heat flux."""
    if component not in ('total', 'conductive', 'convective'):
        raise ValueError("component must be 'total', 'conductive' or 'convective'.")
    if skeleton and view != 'boundary_gauss':
        raise ValueError('Skeleton heat flux requires the boundary_gauss view.')
    state = solution.fields.conservative(view, skeleton=skeleton)
    if component == 'convective':
        return convective_heat_flux(solution, state, species)
    gradient = solution.fields.conservative(view, gradients=True)
    field = solution.equilibrium.magnetic_field(view)
    native = getattr(solution.views, 'glob' if view == 'full' else view)
    if view == 'full':
        xy = solution.mesh.global_state.vertices[solution.mesh.global_state.connectivity]
    elif view == 'simple':
        xy = solution.mesh.global_state.vertices
    elif view == 'gauss':
        solution.mesh.geometry.gauss_volumes
        xy = solution.mesh.derived_geometry.vertices_gauss
    elif view == 'boundary_gauss':
        xy = solution.mesh.boundary_state.vertices_gauss
    else:
        raise ValueError(f'Unsupported heat-flux view {view!r}.')
    cond, conv = parallel_heat_flux(solution, state, gradient, field, species, coordinates=xy,
                                    psi=native.equilibrium.poloidal_flux, classical=classical)
    return cond if component == 'conductive' else conv if component == 'convective' else cond+conv
