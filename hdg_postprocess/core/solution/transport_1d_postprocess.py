import numpy as np

from hdg_postprocess.core.solution import preparation as prep_ops, surfaces as surface_ops


_MODEL_TOL = 1.0e-12
_COEFFICIENT_KEYS = ("chi_i_fs", "chi_e_fs", "d_fs", "nu_mom_fs", "vpinch_fs")
_DIFFUSION_BACKGROUNDS = {
    "chi_i_fs": ("diff_e", "diff_e_min"),
    "chi_e_fs": ("diff_ee", "diff_ee_min"),
    "d_fs": ("diff_n", "diff_n_min"),
    "nu_mom_fs": ("diff_u", "diff_u_min"),
}
_EQUATIONS = {"d_fs": 1, "nu_mom_fs": 2, "chi_i_fs": 3, "chi_e_fs": 4}
_DERIVED_KEYS = ("ne_fs", "te_fs", "ti_fs", "pe_fs", "pi_fs", "dte_dr_fs", "dpe_dr_fs")


def coefficient_keys():
    """Return the saved transport coefficient dataset names."""
    return _COEFFICIENT_KEYS


def derived_keys():
    """Return the derived 1D plasma profile names reconstructed from U_fs/Q_rad_fs."""
    return _DERIVED_KEYS


def raw_transport_profiles(solution, *, dimensional=False):
    """Return saved 1D transport coefficients on the stored rho_grid.

    These are the profiles written by the Fortran transport_1d module before
    runtime blending with background diffusion and before pinch windowing.
    """
    rho_grid = _rho_grid(solution)
    profiles = {"rho_grid": rho_grid}
    for key in _COEFFICIENT_KEYS:
        value = solution.transport_1d.get(key)
        if value is None:
            continue
        values = np.asarray(value, dtype=float).reshape(-1)
        if values.size != rho_grid.size:
            raise ValueError(f"{key} has length {values.size}, expected {rho_grid.size}")
        profiles[key] = _dimensionalize(solution, key, values) if dimensional else values.copy()
    return profiles


def effective_transport_profiles(solution, *, dimensional=False, rho=None, region="main"):
    """Reconstruct perpendicular diffusion and scalar radial pinch in solver order.

    ``main`` follows core below rho=1 and main SOL above it. Other region names
    are ``core``, ``main_sol`` and ``private_flux``. ``rho=None`` uses the saved
    grid; explicit rho values resolve narrow shapes independently of that grid.
    Isotropic additions and numerical stabilization are not included.
    """
    rho = _rho_grid(solution) if rho is None else np.asarray(rho, dtype=float)
    return _evaluate_coefficients(solution, rho, _profile_regions(rho, region), dimensional=dimensional)


def _profile_regions(rho, region):
    if region == "main":
        return np.where(rho <= 1.0, 1, 2)
    ids = {"core": 1, "main_sol": 2, "private_flux": 3}
    if region not in ids:
        raise ValueError("region must be main, core, main_sol or private_flux")
    return np.full(np.shape(rho), ids[region], dtype=int)


def _evaluate_coefficients(solution, rho, regions, *, dimensional=False, effective=True):
    raw = raw_transport_profiles(solution, dimensional=False)
    result = {"rho_grid": np.asarray(rho, dtype=float).copy()}
    params = solution.transport_1d.params
    included = _included_regions(params, regions) if effective else None
    operation = _param_text(params, "profile_operation", "") if effective else ""
    if operation not in ("", "add", "replace"):
        raise ValueError(f"Unknown profile_operation: {operation}")
    for key in _COEFFICIENT_KEYS:
        if key not in raw:
            continue
        values = _project_profile_values(raw["rho_grid"], raw[key], rho)
        if effective:
            if not operation:
                values = np.where(rho <= _MODEL_TOL, 0.0, values)
            if key == "vpinch_fs":
                values = np.zeros_like(values) if operation else _pinch_velocity(params, rho, included, values)
            else:
                values = _background_diffusion(solution, key, rho, values, included, operation)
                values = _band_diffusion(params, key, rho, regions, values)
                values = _far_sol_diffusion(params, key, rho, regions, values)
        result[key] = _dimensionalize(solution, key, values) if dimensional else values
    return result


def _pinch_velocity(params, rho, included, values):
    window = _axis_ramp(rho, _param_scalar(params, "rho_pinch_axis_width", 0.0)) * _edge_cutoff(
        rho, _param_scalar(params, "rho_pinch_model_max", 1.0),
        _param_scalar(params, "rho_pinch_edge_width", 0.0))
    enabled = np.any(np.asarray(params.get("pinch_equations", [1])) > 0)
    velocity = np.where(included & (window > _MODEL_TOL) & enabled, window * values, 0.0)
    return np.where(np.abs(velocity) <= _MODEL_TOL, 0.0, velocity)


def _included_regions(params, regions):
    policy = _param_text(params, "transport_region_policy", "legacy_all_regions")
    if policy == "legacy_all_regions":
        return np.ones(np.shape(regions), dtype=bool)
    if policy == "core_and_main_sol":
        return (regions == 1) | (regions == 2)
    if policy == "core_only":
        return regions == 1
    raise ValueError(f"Unknown transport_region_policy: {policy}")


def _background_diffusion(solution, key, rho, modeled, included, operation):
    params, physics = solution.transport_1d.params, solution.parameters["physics"]
    background_key, floor_key = _DIFFUSION_BACKGROUNDS[key]
    background = float(np.asarray(physics[background_key]).reshape(-1)[0]) + np.zeros_like(rho)
    if _param_scalar(solution.parameters.get("switches", {}), "import_diffusion_1D", 0.0):
        imported_rho = np.asarray(physics["rho_1D"], dtype=float).reshape(-1)
        # Match the legacy importer's slight inward offset beyond either endpoint.
        local_rho = np.where(rho < imported_rho[0], imported_rho[0] + 1e-10, rho)
        local_rho = np.where(rho > imported_rho[-1], imported_rho[-1] - 1e-10, local_rho)
        background += _project_profile_values(imported_rho, physics[background_key + "_1D"], local_rho)
    if operation:
        # Prescribed tables are evaluated at the axis and clamp at both endpoints.
        # The solver applies them directly, without the calculated model's floors or blend.
        prescribed = background + modeled if operation == "add" else modeled
        return np.where(included, prescribed, background)
    weight = np.where(included, _edge_cutoff(
        np.maximum(rho, 0.0), _param_scalar(params, "rho_diffusion_model_max", 1.0),
        _param_scalar(params, "rho_blend_width", 0.0)), 0.0)
    return background + weight * (np.maximum(modeled, _param_scalar(params, floor_key, 0.0)) - background)


def _band_diffusion(params, key, rho, regions, background):
    equation = _EQUATIONS[key]
    if equation not in np.asarray(params.get("band_equations", [])).reshape(-1):
        return background
    start, plateau_start, _, plateau_end, end = np.asarray(params["band_rho"], dtype=float).reshape(5)
    weight = _smoothstep01((rho - start) / (plateau_start - start)) * _smoothstep01(
        (end - rho) / (end - plateau_end))
    weight = np.where(np.isin(regions, [1, 2, 3]), weight, 0.0)
    target = np.asarray(params["band_diff"], dtype=float).reshape(4)[equation - 1]
    return (1.0 - weight) * background + weight * target


def _far_sol_diffusion(params, key, rho, regions, background):
    target = np.asarray(params.get("far_sol_min", np.zeros(4)), dtype=float).reshape(4)[_EQUATIONS[key] - 1]
    if target <= 0.0:
        return background
    sol_start, sol_end = np.asarray(params["far_sol_rho"], dtype=float).reshape(2)
    pfr_start, pfr_end = np.asarray(params["far_sol_pfr_rho"], dtype=float).reshape(2)
    weight = np.where(regions == 2, _smoothstep01((rho - sol_start) / (sol_end - sol_start)), 0.0)
    weight = np.where(regions == 3, _smoothstep01((rho - pfr_start) / (pfr_end - pfr_start)), weight)
    return background + weight * np.maximum(target - background, 0.0)


def transport_profile(solution, name, *, effective=True, dimensional=True, rho=None, region="main"):
    """Return one raw/effective profile, optionally on explicit rho values."""
    return transport_coefficients(solution, effective=effective, dimensional=dimensional,
                                  rho=rho, region=region)[name]


def derived_transport_profiles(solution, *, dimensional=True):
    """Reconstruct derived 1D plasma profiles from saved reduced transport data.

    The returned quantities are derived from U_fs and Q_rad_fs rather than read
    directly from HDF5. This keeps the saved transport output compact while
    still exposing the most useful thermodynamic profiles in postprocessing.
    """
    rho_grid = _rho_grid(solution)
    u_fs = np.asarray(solution.transport_1d.U_fs, dtype=float)
    q_rad_fs = np.asarray(solution.transport_1d.Q_rad_fs, dtype=float)
    if u_fs.ndim != 2 or q_rad_fs.ndim != 2:
        raise ValueError("transport_1d U_fs and Q_rad_fs must be two-dimensional arrays")
    if u_fs.shape[0] != rho_grid.size:
        raise ValueError(f"U_fs has shape {u_fs.shape}, expected first dimension {rho_grid.size}")
    if q_rad_fs.shape[0] != rho_grid.size:
        raise ValueError(f"Q_rad_fs has shape {q_rad_fs.shape}, expected first dimension {rho_grid.size}")

    cons_idx = solution.metadata.indices.conservative
    rho_idx = cons_idx[b"rho"]
    gamma_idx = cons_idx[b"Gamma"]
    nei_idx = cons_idx[b"nEi"]
    nee_idx = cons_idx[b"nEe"]

    rho_u = u_fs[:, rho_idx]
    gamma_u = u_fs[:, gamma_idx]
    nei_u = u_fs[:, nei_idx]
    nee_u = u_fs[:, nee_idx]
    q_rho = q_rad_fs[:, rho_idx]
    q_nee = q_rad_fs[:, nee_idx]

    mref = float(np.asarray(solution.parameters["physics"]["Mref"]).reshape(-1)[0])
    pref = 2.0 / (3.0 * mref)
    with np.errstate(divide="ignore", invalid="ignore"):
        ne_fs = rho_u
        te_fs = pref * nee_u / rho_u
        ti_fs = pref * (nei_u / rho_u - 0.5 * gamma_u**2 / rho_u**2)
        pe_fs = pref * nee_u
        pi_fs = pref * (nei_u - 0.5 * gamma_u**2 / rho_u)
        dpe_dr_fs = pref * q_nee
        dte_dr_fs = pref * (q_nee / rho_u - nee_u * q_rho / rho_u**2)

    derived = {
        "rho_grid": rho_grid.copy(),
        "ne_fs": ne_fs,
        "te_fs": te_fs,
        "ti_fs": ti_fs,
        "pe_fs": pe_fs,
        "pi_fs": pi_fs,
        "dte_dr_fs": dte_dr_fs,
        "dpe_dr_fs": dpe_dr_fs,
    }
    for key, values in list(derived.items()):
        if key == "rho_grid":
            continue
        array = np.asarray(values, dtype=float)
        array[~np.isfinite(array)] = np.nan
        derived[key] = _dimensionalize_derived(solution, key, array) if dimensional else array
    return derived


def transport_coefficients(solution, *, view=None, effective=True, dimensional=True, rho=None, region="main"):
    """Return coefficients on a radial branch or directly evaluated at mesh points.

    Explicit ``rho`` and ``region`` select a 1D branch. Mesh views instead use
    local geometry and cannot override rho/region. Shapes are applied after
    interpolating raw coefficients, so narrow bands are not grid-smoothed.
    """
    if view is None:
        if not effective and rho is None:
            return raw_transport_profiles(solution, dimensional=dimensional)
        local_rho = _rho_grid(solution) if rho is None else np.asarray(rho, dtype=float)
        return _evaluate_coefficients(solution, local_rho, _profile_regions(local_rho, region),
                                      dimensional=dimensional, effective=effective)
    if rho is not None or region != "main":
        raise ValueError("rho and region select 1D profiles; mesh views use local geometry")
    return projected_transport_profiles(solution, view=view, effective=effective, dimensional=dimensional)


def project_transport_profile(solution, name, *, view="simple", effective=True, dimensional=True):
    """Evaluate one transport coefficient at the requested solution view."""
    return projected_transport_profiles(solution, view=view, effective=effective, dimensional=dimensional)[name]


def projected_transport_profiles(solution, *, view="simple", effective=True, dimensional=True):
    """Evaluate coefficients at local rho/topology, not interpolated shaped curves."""
    view = _normalize_projection_view(view)
    rho_grid = _rho_grid(solution)
    rho = transport_rho_field(solution, view=view)
    regions = _transport_region_field(solution, view, rho) if effective else np.zeros_like(rho, dtype=int)
    projected = _evaluate_coefficients(solution, rho, regions, effective=effective, dimensional=dimensional)
    projected["rho_grid"] = rho_grid.copy()
    projected["rho"] = rho
    return projected


def transport_rho_field(solution, *, view="simple"):
    """Use saved solver rho at nodes; Gauss rho uses interpolated nodal flux."""
    view = _normalize_projection_view(view)
    if view == "gauss":
        return surface_ops.rho_field(solution, target="gauss")
    if view == "simple":
        prep_ops.ensure_simple_solution(solution)
        equilibrium = solution.views.simple.equilibrium
    else:
        prep_ops.ensure_full_solution(solution)
        equilibrium = solution.views.glob.equilibrium
    if equilibrium.rho_pol_norm is not None:
        return np.asarray(equilibrium.rho_pol_norm, dtype=float)
    return np.sqrt(np.clip(np.asarray(equilibrium.poloidal_flux, dtype=float), 0.0, None))


def _transport_region_field(solution, view, rho):
    raw_geometry = solution.raw.equilibriums[0]
    saved_ids = raw_geometry.get("topology_ids", {})
    ids = {name: int(np.asarray(saved_ids.get(name, value)).reshape(-1)[0])
           for name, value in (("core", 1), ("main_sol", 2), ("private_flux", 3))}
    if view != "gauss":
        equilibrium = solution.views.simple.equilibrium if view == "simple" else solution.views.glob.equilibrium
        if equilibrium.topology_region is not None:
            labels = np.asarray(equilibrium.topology_region)
            return np.select([labels == ids[name] for name in ids], [1, 2, 3], default=0)
    params = solution.transport_1d.params
    needs_topology = (not np.all(_included_regions(params, np.array([0]))) or
                      np.any(np.asarray(params.get("band_equations", [])) > 0) or
                      np.any(np.asarray(params.get("far_sol_min", [])) > 0))
    if not needs_topology:
        return np.zeros_like(rho, dtype=int)
    geometry = raw_geometry.get("heat_geometry", {})
    if "lcfs_contour" not in geometry:
        raise ValueError("Effective transport requires saved topology_region or magnetic/lcfs_contour for this policy/shaping")
    # Classify coordinates rather than interpolating integer region labels.
    from matplotlib.path import Path
    coordinates = solution.mesh.global_state.vertices
    if view != "simple":
        coordinates = coordinates[solution.mesh.global_state.connectivity]
    if view == "gauss":
        coordinates = np.einsum("ij,kjd->kid", solution.mesh.metadata.reference_element["N"], coordinates)
    core = Path(geometry["lcfs_contour"]).contains_points(coordinates.reshape(-1, 2)).reshape(rho.shape)
    return np.where(core, 1, np.where(rho < 1.0, 3, 2))


def _rho_grid(solution):
    rho_grid = solution.transport_1d.rho_grid
    if rho_grid is None:
        raise ValueError("The solution file does not contain transport_1d/profiles/rho_grid")
    return np.asarray(rho_grid, dtype=float).reshape(-1)


def _param_scalar(params, name, default):
    value = params.get(name, default)
    if value is default:
        return float(default)
    return float(np.asarray(value).reshape(-1)[0])


def _param_text(params, name, default):
    value = np.asarray(params.get(name, default)).reshape(-1)[0]
    if isinstance(value, bytes):
        value = value.decode()
    return str(value).strip()


def _normalize_projection_view(view):
    normalized = "full" if view == "glob" else view
    if normalized in {"simple", "full", "gauss"}:
        return normalized
    raise ValueError(f"Unsupported transport projection view: {view}")


def _project_profile_values(rho_grid, values, local_rho):
    rho_grid = np.asarray(rho_grid, dtype=float)
    values = np.asarray(values, dtype=float)
    finite_mask = np.isfinite(rho_grid) & np.isfinite(values)
    if not np.any(finite_mask):
        raise ValueError("rho and values must contain at least one finite point")
    order = np.argsort(rho_grid[finite_mask])
    rho_sorted = rho_grid[finite_mask][order]
    values_sorted = values[finite_mask][order]
    clipped_rho = np.clip(np.asarray(local_rho, dtype=float), rho_sorted[0], rho_sorted[-1])
    projected = np.interp(clipped_rho.reshape(-1), rho_sorted, values_sorted)
    return projected.reshape(clipped_rho.shape)


def _dimensionalize(solution, name, values):
    values = np.asarray(values, dtype=float)
    adim = solution.parameters["adimensionalization"]
    if name == "vpinch_fs":
        speed_scale = float(adim.get("speed_scale", adim["length_scale"] / adim["time_scale"]))
        return values * speed_scale
    diffusion_scale = float(adim.get("diffusion_scale", adim["length_scale"] ** 2 / adim["time_scale"]))
    return values * diffusion_scale


def _dimensionalize_derived(solution, name, values):
    values = np.asarray(values, dtype=float)
    adim = solution.parameters["adimensionalization"]
    pressure_scale = float(adim["density_scale"]) * float(adim["temperature_scale"]) * float(adim["charge_scale"])
    if name == "ne_fs":
        return values * float(adim["density_scale"])
    if name in {"te_fs", "ti_fs"}:
        return values * float(adim["temperature_scale"])
    if name in {"pe_fs", "pi_fs"}:
        return values * pressure_scale
    if name in {"dte_dr_fs"}:
        return values * float(adim["temperature_scale"]) / float(adim["length_scale"])
    if name in {"dpe_dr_fs"}:
        return values * pressure_scale / float(adim["length_scale"])
    return values


def _smoothstep01(s):
    clipped = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def _axis_ramp(rho, width):
    rho = np.asarray(rho, dtype=float)
    if width <= _MODEL_TOL:
        return np.where(rho > 0.0, 1.0, 0.0)
    ramp = _smoothstep01(rho / width)
    ramp = np.where(rho <= 0.0, 0.0, ramp)
    ramp = np.where(rho >= width, 1.0, ramp)
    return ramp


def _edge_cutoff(rho, rho_max, width):
    rho = np.asarray(rho, dtype=float)
    if width <= _MODEL_TOL:
        return np.where(rho >= rho_max, 0.0, 1.0)
    rho_start = rho_max - width
    cutoff = np.ones_like(rho, dtype=float)
    cutoff = np.where(rho >= rho_max, 0.0, cutoff)
    transition = (rho > rho_start) & (rho < rho_max)
    cutoff[transition] = 1.0 - _smoothstep01((rho[transition] - rho_start) / width)
    return cutoff
