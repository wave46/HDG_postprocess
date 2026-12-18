"""Reconstruct the deposited energy of HDG Gaussian volume sources."""

import numpy as np

from hdg_postprocess.core.solution import preparation as prep_ops


def _scalar(value):
    return float(np.asarray(value).item())


def _axis_center(solution, testcase, length_scale):
    physics = solution.parameters["physics"]
    if 60 <= testcase <= 69:
        return _scalar(solution.parameters["geometry"]["Major_radius"]), 0.0
    return (_scalar(physics["r_axis"]) * length_scale,
            _scalar(physics["z_axis"]) * length_scale)


def _deposited_fraction(vertices, volumes, rc, zc, sigmar, sigmaz):
    """Integrate the normalized, three-width-truncated profile on the mesh."""
    if not np.isfinite([rc, zc, sigmar, sigmaz]).all() or min(rc, sigmar, sigmaz) <= 0:
        raise ValueError("Invalid Gaussian source centre or widths in the solution")
    r = (vertices[..., 0] - rc) / sigmar
    z = (vertices[..., 1] - zc) / sigmaz
    active = (np.abs(r) < 3.0) & (np.abs(z) < 3.0)
    shape = np.exp(-r[active] ** 2 - z[active] ** 2)
    return np.sum(shape * volumes[active]) / (2 * np.pi**2 * rc * sigmar * sigmaz)


def calculate_gaussian_heating_totals(solution):
    """Return the deposited ion and electron Gaussian heating in watts, or None.

    Explicit source groups store physical coordinates and nominal full-torus
    powers. The older PHYS_LST heating values are stored normalized and retain
    their original testcase restriction and peak-amplitude cutoff.
    """
    physics = solution.parameters["physics"]
    testcase = int(_scalar(solution.parameters.get("switches", {}).get("testcase", -1)))
    legacy_power = _scalar(physics.get("heating_power", 0.0))
    legacy_active = 50 <= testcase <= 59 and legacy_power > 0.0

    profiles = []
    explicit = physics.get("gaussian_sources")
    if explicit is not None:
        if ("r_center_m" in explicit) != ("z_center_m" in explicit):
            raise ValueError("Fixed Gaussian source centres require both R and Z coordinates")
        zeros = np.zeros_like(explicit["ion_power_W"])
        profiles = np.column_stack([
            explicit["dr_m"], explicit["dz_m"], explicit["sigmar_m"], explicit["sigmaz_m"],
            explicit.get("r_center_m", zeros), explicit.get("z_center_m", zeros),
            explicit["ion_power_W"], explicit["electron_power_W"],
        ])
        if not np.isfinite(profiles).all() or np.any(profiles[:, 6:] < 0.0):
            raise ValueError("Invalid Gaussian source parameters in the solution")
        profiles = profiles[np.any(profiles[:, 6:] != 0.0, axis=1)]

    if len(profiles) == 0 and not legacy_active:
        return None
    if solution.ndim != 2:
        raise NotImplementedError("Reconstructed Gaussian heating requires a 2D solution")

    prep_ops.ensure_gauss_volumes(solution)
    vertices = solution.mesh.derived_geometry.vertices_gauss
    volumes = solution.mesh.derived_geometry.gauss_volumes
    adim = solution.parameters["adimensionalization"]
    length_scale = _scalar(adim["length_scale"])
    totals = np.zeros(2)

    for dr, dz, sigmar, sigmaz, rc, zc, ion_power, electron_power in profiles:
        if rc <= 0.0:
            axis_r, axis_z = _axis_center(solution, testcase, length_scale)
            rc, zc = axis_r + dr, axis_z + dz
        fraction = _deposited_fraction(vertices, volumes, rc, zc, sigmar, sigmaz)
        totals += fraction * np.array([ion_power, electron_power])

    if legacy_active:
        axis_r, axis_z = _axis_center(solution, testcase, length_scale)
        rc = axis_r + _scalar(physics["heating_dr"]) * length_scale
        zc = axis_z + _scalar(physics["heating_dz"]) * length_scale
        sigmar = _scalar(physics["heating_sigmar"]) * length_scale
        sigmaz = _scalar(physics["heating_sigmaz"]) * length_scale
        fraction = _deposited_fraction(vertices, volumes, rc, zc, sigmar, sigmaz)
        peak_normalized = legacy_power / (2 * np.pi**2 * rc * sigmar * sigmaz / length_scale**3)
        if peak_normalized > 1e-10:
            power_scale = (_scalar(adim["density_scale"]) * _scalar(adim["mass_scale"])
                           * _scalar(adim["speed_scale"])**2 * length_scale**3 / _scalar(adim["time_scale"]))
            if "heating_ion_fraction" in physics:
                ion_fraction = _scalar(physics["heating_ion_fraction"])
            else:
                equation = _scalar(physics["heating_equation"])
                if equation not in (3, 4):
                    raise ValueError("Legacy Gaussian heating requires heating_equation = 3 or 4")
                ion_fraction = float(equation == 3)
            if not 0.0 <= ion_fraction <= 1.0:
                raise ValueError("Invalid heating_ion_fraction in the solution")
            totals += fraction * legacy_power * power_scale * np.array([ion_fraction, 1 - ion_fraction])

    return tuple(totals)
