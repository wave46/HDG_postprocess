import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator
import numpy as np

from hdg_postprocess.routines.plasma import (
    calculate_M_cons,
    calculate_Te_cons,
    calculate_Ti_cons,
    calculate_k_cons,
    calculate_n_cons,
    calculate_nn_cons,
)
from hdg_postprocess.core.solution import preparation as prep_ops
from hdg_postprocess.core.solution.poloidal import poloidal_physical_fields


SIGNED_CMAP = "RdBu_r"
POSITIVE_CMAP = "magma"


def plot_overview(solution, n_levels=100):
    prep_ops.ensure_simple_solution(solution)
    simple_solution = solution.views.simple.solution.conservative

    solutions_dimensional = simple_solution.copy()
    colorbar_labels = []

    for i in range(solution.neq):
        cons_variable = solution.parameters["physics"]["conservative_variable_names"][i]
        if cons_variable == b"rho":
            solutions_dimensional[:, i] *= solution.parameters["adimensionalization"]["density_scale"]
            colorbar_labels.append(r"n, m$^{-3}$")
            solutions_dimensional[solutions_dimensional[:, i] < 1e8, i] = 1e8
        elif cons_variable == b"Gamma":
            solutions_dimensional[:, i] *= (
                solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["speed_scale"]
            )
            colorbar_labels.append(r"$\Gamma$, m$^{-2}$ s$^{-1}$")
        elif cons_variable == b"nEi":
            solutions_dimensional[:, i] *= (
                solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["specific_energy_scale"]
            )
            colorbar_labels.append(r"nE$_i$, m$^{-1}$ s$^{-2}$")
        elif cons_variable == b"nEe":
            solutions_dimensional[:, i] *= (
                solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["specific_energy_scale"]
            )
            colorbar_labels.append(r"nE$_e$, m$^{-1}$ s$^{-2}$")
        elif cons_variable == b"rhon":
            solutions_dimensional[:, i] *= solution.parameters["adimensionalization"]["density_scale"]
            colorbar_labels.append(r"$n_n$, m$^{-3}$")
            solutions_dimensional[solutions_dimensional[:, i] < 1e8, i] = 1e8
        elif cons_variable == b"k":
            solutions_dimensional[:, i] *= solution.parameters["adimensionalization"]["speed_scale"] ** 2
            colorbar_labels.append(r"$k$, m$^{-2}$/s$^{-2}$")
        elif cons_variable == b"Gamman":
            solutions_dimensional[:, i] *= (
                solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["speed_scale"]
            )
            colorbar_labels.append(r"$\Gamma_n$, m$^{-2}$ s$^{-1}$")
        else:
            raise NameError("Unknown conservative varibale")

    prep_ops.ensure_connectivity_big(solution)
    n_lines = int(np.floor(solution.neq / 2 + 0.5))
    fig, axes = plt.subplots(n_lines, 2, figsize=(15, 7.5 * n_lines))

    for i in range(solution.neq):
        cons_variable = solution.parameters["physics"]["conservative_variable_names"][i]
        if (cons_variable != b"Gamma") and (cons_variable != b"k") and (cons_variable != b"Gamman"):
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                solutions_dimensional[:, i],
                ax=axes[i // 2, i % 2],
                log=True,
                label=colorbar_labels[i],
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
                cmap=POSITIVE_CMAP,
            )
        else:
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                solutions_dimensional[:, i],
                ax=axes[i // 2, i % 2],
                log=False,
                label=colorbar_labels[i],
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
            )

    return fig, axes, solutions_dimensional


def plot_overview_difference(solution, second_solution, n_levels=100):
    prep_ops.ensure_simple_solution(solution)
    prep_ops.ensure_simple_solution(second_solution)
    left_simple_solution = solution.views.simple.solution.conservative
    right_simple_solution = second_solution.views.simple.solution.conservative

    difference_dimensional = left_simple_solution.copy() - right_simple_solution.copy()
    colorbar_labels = []
    for i in range(solution.neq):
        cons_variable = solution.parameters["physics"]["conservative_variable_names"][i]
        if cons_variable == b"rho":
            difference_dimensional[:, i] *= solution.parameters["adimensionalization"]["density_scale"]
            colorbar_labels.append(r"n, m$^{-3}$")
        elif cons_variable == b"Gamma":
            difference_dimensional[:, i] *= (
                solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["speed_scale"]
            )
            colorbar_labels.append(r"$\Gamma$, m$^{-2}$ s$^{-1}$")
        elif cons_variable == b"nEi":
            difference_dimensional[:, i] *= (
                solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["specific_energy_scale"]
            )
            colorbar_labels.append(r"nE$_i$, m$^{-1}$ s$^{-2}$")
        elif cons_variable == b"nEe":
            difference_dimensional[:, i] *= (
                solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["specific_energy_scale"]
            )
            colorbar_labels.append(r"nE$_e$, m$^{-1}$ s$^{-2}$")
        elif cons_variable == b"rhon":
            difference_dimensional[:, i] *= solution.parameters["adimensionalization"]["density_scale"]
            colorbar_labels.append(r"$n_n$, m$^{-3}$")
        elif cons_variable == b"k":
            difference_dimensional[:, i] *= solution.parameters["adimensionalization"]["speed_scale"] ** 2
            colorbar_labels.append(r"$k$, m$^{-2}$/s$^{-2}$")
        else:
            raise NameError("Unknown conservative varibale")

    prep_ops.ensure_connectivity_big(solution)
    n_lines = int(np.floor(solution.neq / 2 + 0.5))
    fig, axes = plt.subplots(n_lines, 2, figsize=(15, 7.5 * n_lines))

    for i in range(solution.neq):
        cons_variable = solution.parameters["physics"]["conservative_variable_names"][i]
        if cons_variable != b"Gamma":
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                difference_dimensional[:, i],
                ax=axes[i // 2, i % 2],
                log=False,
                label=colorbar_labels[i],
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
            )
        else:
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                difference_dimensional[:, i],
                ax=axes[i // 2, i % 2],
                log=False,
                label=colorbar_labels[i],
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
                cmap=SIGNED_CMAP,
            )
    return fig, axes, difference_dimensional


def plot_overview_physical(solution, n_levels=100, limits=None, ticks=None, *, plane=None):
    if solution.ndim == 3:
        return _plot_poloidal_overview(solution, n_levels, limits, ticks, plane)
    if plane is not None:
        raise ValueError("plane is only available for 3D checkpoints.")
    prep_ops.ensure_simple_physical(solution)

    colorbar_labels = [r"n [m$^{-3}$]", r"$n_n$ [m$^{-3}$]", r"$T_i [eV]$", r"$T_e [eV] $", r"M", r"$k$ [m$^2$/s$^2$]"]
    simple_phys = solution.views.simple.solution.physical
    simple_cons = solution.views.simple.solution.conservative
    solutions_plot = np.zeros_like(solution.views.simple.solution.conservative)
    solutions_plot[:, 0] = simple_phys[:, 0]
    solutions_plot[:, 1] = simple_phys[:, -1]
    if solution.neq > 2:
        solutions_plot[:, 2] = simple_phys[:, 6]
        solutions_plot[:, 3] = simple_phys[:, 7]
    if solution.neq > 4:
        solutions_plot[:, 1] = simple_phys[:, 10]
    if solution.neq > 5:
        sixth_cons_variable = solution.parameters["physics"]["conservative_variable_names"][5]
        if sixth_cons_variable == b"k":
            solutions_plot[:, 5] = simple_phys[:, 11]
            colorbar_labels[5] = r"$k$ [m$^2$/s$^2$]"
        elif sixth_cons_variable == b"Gamman":
            solutions_plot[:, 5] = (
                simple_cons[:, 5]
                * solution.parameters["adimensionalization"]["density_scale"]
                * solution.parameters["adimensionalization"]["speed_scale"]
            )
            colorbar_labels[5] = r"$\Gamma_n$ [m$^{-2}$ s$^{-1}$]"
    solutions_plot[:, 4] = simple_phys[:, 9]

    prep_ops.ensure_connectivity_big(solution)
    n_lines = int(np.floor(solution.neq / 2 + 0.5))
    fig, axes = plt.subplots(n_lines, 2, figsize=(15, 7.5 * n_lines))

    for i in range(solution.neq):
        limit = None if limits is None else limits[i]
        tick = None if ticks is None else ticks[i]
        if (i != 4) and (i != 5):
            data = solutions_plot[:, i].copy()
            if (i == 0) or (i == 1):
                data[data < 0] = 1e8
            else:
                data[data < 0] = 1e-3
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                data,
                ax=axes[i // 2, i % 2],
                log=True,
                label=colorbar_labels[i],
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
                limits=limit,
                ticks=tick,
            )
        else:
            data = solutions_plot[:, i].copy()
            data[np.where(np.isnan(data))] = 0
            if i == 4:
                axes[i // 2, i % 2] = solution.mesh.plot.full(
                    data,
                    ax=axes[i // 2, i % 2],
                    log=False,
                    label=colorbar_labels[i],
                    connectivity=solution.mesh.derived_geometry.connectivity_big,
                    n_levels=n_levels,
                    limits=limit,
                    cmap=SIGNED_CMAP,
                )
            else:
                axes[i // 2, i % 2] = solution.mesh.plot.full(
                    data,
                    ax=axes[i // 2, i % 2],
                    log=False,
                    label=colorbar_labels[i],
                    connectivity=solution.mesh.derived_geometry.connectivity_big,
                    n_levels=n_levels,
                    limits=limit,
                )
    return fig, axes, solutions_plot


def _plot_poloidal_overview(solution, n_levels, limits, ticks, plane):
    values, labels, angle = poloidal_physical_fields(solution, plane)
    mesh = solution.mesh
    if mesh.metadata.p_order is not None:
        connectivity = mesh.geometry.connectivity_big
    else:
        triangles = [[0, 1, 2]] if mesh.mesh_parameters["element_type"] == "triangle" else [[0, 1, 2], [0, 2, 3]]
        connectivity = mesh.global_state.connectivity[:, triangles].reshape(-1, 3)

    n_rows = len(labels) // 2
    fig, axes = plt.subplots(n_rows, 2, squeeze=False, figsize=(12, 5 * n_rows), constrained_layout=True)
    for i, (ax, label) in enumerate(zip(axes.flat, labels)):
        mesh.plot.full(
            values[:, i], ax=ax, label=label, connectivity=connectivity, n_levels=n_levels,
            limits=None if limits is None else limits[i], ticks=None if ticks is None else ticks[i],
            cmap=SIGNED_CMAP if i == 1 else POSITIVE_CMAP,
        )
    if angle is None:
        fig.suptitle("Toroidal average over the saved sector")
    else:
        fig.suptitle(f"Poloidal plane {plane} (φ = {np.degrees(angle):.3g}°)")
    return fig, axes, values


def plot_overview_physical_difference(solution, second_solution, n_levels=100):
    prep_ops.ensure_simple_physical(solution)
    prep_ops.ensure_simple_physical(second_solution)

    colorbar_labels = [r"n, m$^{-3}$", r"$n_n$, m$^{-3}$", r"$T_i$", r"$T_e$", r"M", r"k"]
    left_simple_phys = solution.views.simple.solution.physical
    right_simple_phys = second_solution.views.simple.solution.physical
    left_simple_cons = solution.views.simple.solution.conservative
    right_simple_cons = second_solution.views.simple.solution.conservative
    solutions_plot = np.zeros_like(solution.views.simple.solution.conservative)
    solutions_plot[:, 0] = left_simple_phys[:, 0] - right_simple_phys[:, 0]
    solutions_plot[:, 4] = left_simple_phys[:, 9] - right_simple_phys[:, 9]
    if solution.neq > 2:
        solutions_plot[:, 2] = left_simple_phys[:, 6] - right_simple_phys[:, 6]
        solutions_plot[:, 3] = left_simple_phys[:, 7] - right_simple_phys[:, 7]
    if solution.neq > 4:
        solutions_plot[:, 1] = left_simple_phys[:, 10] - right_simple_phys[:, 10]
    if solution.neq > 5:
        sixth_cons_variable = solution.parameters["physics"]["conservative_variable_names"][5]
        if sixth_cons_variable == b"k":
            solutions_plot[:, 5] = left_simple_phys[:, 11] - right_simple_phys[:, 11]
            colorbar_labels[5] = r"k"
        elif sixth_cons_variable == b"Gamman":
            solutions_plot[:, 5] = (
                left_simple_cons[:, 5] - right_simple_cons[:, 5]
            ) * solution.parameters["adimensionalization"]["density_scale"] * solution.parameters["adimensionalization"]["speed_scale"]
            colorbar_labels[5] = r"$\Gamma_n$, m$^{-2}$ s$^{-1}$"

    prep_ops.ensure_connectivity_big(solution)
    n_lines = int(np.floor(solution.neq / 2 + 0.5))
    fig, axes = plt.subplots(n_lines, 2, figsize=(15, 7.5 * n_lines))

    for i in range(solution.neq):
        if i == 4:
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                solutions_plot[:, i],
                ax=axes[i // 2, i % 2],
                log=False,
                label=colorbar_labels[i],
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
                cmap=SIGNED_CMAP,
            )
        else:
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                solutions_plot[:, i],
                ax=axes[i // 2, i % 2],
                log=False,
                label=colorbar_labels[i],
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
            )
    return fig, axes, solutions_plot


def plot_variables_overview(solution, variable_list, labels, limits, n_levels, ticks, tick_lables, logs, title=None):
    defined_variables = ["n", "nn", "te", "ti", "M", "dnn", "k", "dk"]
    for variable in variable_list:
        if variable not in defined_variables:
            raise KeyError(f"{variable} is not in the list of posible variables: {defined_variables}")

    prep_ops.ensure_connectivity_big(solution)
    prep_ops.ensure_simple_solution(solution)
    simple_solution = solution.views.simple.solution.conservative

    var_to_plot = len(variable_list)
    if var_to_plot == 1:
        fig, axes = plt.subplots(1, 1, figsize=(7.5, 7.5))
    else:
        n_lines = int(np.floor(var_to_plot / 2 + 0.5))
        fig, axes = plt.subplots(n_lines, 2, figsize=(15, 7.5 * n_lines))
    if title is not None:
        fig.suptitle(title)

    res = {}
    for i, (variable, label, limit, tick, tick_label, log) in enumerate(
        zip(variable_list, labels, limits, ticks, tick_lables, logs)
    ):
        if variable == "n":
            data = calculate_n_cons(
                simple_solution, solution.parameters["adimensionalization"]["density_scale"], solution.metadata.indices.conservative
            )
        elif variable == "nn":
            data = calculate_nn_cons(
                simple_solution, solution.parameters["adimensionalization"]["density_scale"], solution.metadata.indices.conservative
            )
        elif variable == "te":
            data = calculate_Te_cons(
                simple_solution,
                solution.parameters["adimensionalization"]["temperature_scale"],
                solution.parameters["physics"]["Mref"],
                solution.metadata.indices.conservative,
            )
        elif variable == "ti":
            data = calculate_Ti_cons(
                simple_solution,
                solution.parameters["adimensionalization"]["temperature_scale"],
                solution.parameters["physics"]["Mref"],
                solution.metadata.indices.conservative,
            )
        elif variable == "M":
            data = calculate_M_cons(simple_solution, solution.metadata.indices.conservative)
        elif variable == "dnn":
            data = solution.neutrals.dnn("simple")
        elif variable == "k":
            data = calculate_k_cons(
                simple_solution,
                solution.parameters["adimensionalization"]["speed_scale"] ** 2,
                solution.metadata.indices.conservative,
            )
        elif variable == "dk":
            data = solution.turbulence.dk("simple")
        data[np.isnan(data)] = limit[0]
        if log:
            data[data < 0] = 10.0 ** limit[0]
        res[variable] = data
        cmap = SIGNED_CMAP if variable == "M" else POSITIVE_CMAP
        if var_to_plot > 2:
            axes[i // 2, i % 2] = solution.mesh.plot.full(
                data,
                ax=axes[i // 2, i % 2],
                log=log,
                label=label,
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
                ticks=tick,
                tick_labels=tick_label,
                limits=limit,
                cmap=cmap,
            )
        elif var_to_plot == 2:
            axes[i % 2] = solution.mesh.plot.full(
                data,
                ax=axes[i % 2],
                log=log,
                label=label,
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
                ticks=tick,
                tick_labels=tick_label,
                limits=limit,
                cmap=cmap,
            )
        else:
            axes = solution.mesh.plot.full(
                data,
                ax=axes,
                log=log,
                label=label,
                connectivity=solution.mesh.derived_geometry.connectivity_big,
                n_levels=n_levels,
                ticks=tick,
                tick_labels=tick_label,
                limits=limit,
                cmap=cmap,
            )
    plt.tight_layout()
    return fig, axes, res


_TRANSPORT_SYMBOLS = {
    "chi_i_fs": r"$\chi_i$",
    "chi_e_fs": r"$\chi_e$",
    "d_fs": r"$D$",
    "nu_mom_fs": r"$\nu_{mom}$",
    "vpinch_fs": r"$v_{pinch}$",
}


def _transport_label(key, dimensional):
    units = ("m/s" if key == "vpinch_fs" else r"m$^2$/s") if dimensional else "normalized"
    return f"{_TRANSPORT_SYMBOLS[key]} [{units}]"


def _transport_axes(data, coefficients, axes, figsize):
    keys = [key for key in _TRANSPORT_SYMBOLS if key in data] if coefficients is None else coefficients
    keys = [keys] if isinstance(keys, str) else list(keys)
    if not keys:
        raise ValueError("No transport coefficients selected")
    for key in keys:
        if key not in _TRANSPORT_SYMBOLS or key not in data:
            raise KeyError(f"Transport coefficient unavailable: {key}")
    if axes is None:
        columns = min(3, len(keys))
        rows = (len(keys) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, squeeze=False,
                                 figsize=figsize or (4.7 * columns, 4.0 * rows), constrained_layout=True)
        for ax in axes.ravel()[len(keys):]:
            ax.set_axis_off()
    else:
        axes = np.asarray(axes, dtype=object)
        if axes.size < len(keys):
            raise ValueError("Provide one axis per selected transport coefficient")
        fig = axes.flat[0].figure
    return fig, axes, keys


def _transport_plot_rho(solution, region):
    """Resolve narrow prescribed shapes as well as the saved raw-profile grid."""
    grid = np.asarray(solution.transport_1d.rho_grid, dtype=float).reshape(-1)
    samples = [grid]
    for name in ("band_rho", "far_sol_rho", "far_sol_pfr_rho"):
        edges = solution.transport_1d.params.get(name)
        if edges is not None:
            edges = np.asarray(edges, dtype=float).reshape(-1)
            samples.extend(np.linspace(a, b, 17) for a, b in zip(edges[:-1], edges[1:]))
            if name != "far_sol_pfr_rho":
                samples.append([edges[-1] + .25 * (edges[-1] - edges[0])])
    for equilibrium in solution.raw.equilibriums:
        if "rho_pol_norm" in equilibrium:
            samples.append([np.nanmax(equilibrium["rho_pol_norm"])])
    landmarks = np.concatenate(samples)
    lower, upper = max(0.0, landmarks.min()), max(1.0, landmarks.max())
    if region in ("core", "private_flux"):
        upper = 1.0
    elif region == "main_sol":
        lower = 1.0
    rho = np.unique(np.r_[landmarks, np.linspace(lower, upper, 400)])
    return rho[(rho >= lower) & (rho <= upper)]


def plot_transport_profiles(solution, *, coefficients=None, axes=None, rho=None, region="main",
                            effective=True, dimensional=True, log=True, limits=None,
                            label=None, figsize=None, **plot_kwargs):
    """Plot transport versus rho, returning (figure, axes, evaluated data).

    Diffusion defaults to log scale and pinch to linear. ``limits`` maps
    coefficient names to y-limits in the displayed units. Supplied axes and
    ``label`` support overlays; remaining kwargs go to Axes.plot.
    """
    if rho is None and effective:
        if solution.transport_1d.rho_grid is None:
            raise ValueError("The solution file does not contain transport_1d/profiles/rho_grid")
        rho = _transport_plot_rho(solution, region)
    data = solution.transport_1d.coefficient_profiles(rho=rho, region=region,
                                                    effective=effective, dimensional=dimensional)
    fig, axes, keys = _transport_axes(data, coefficients, axes, figsize)
    for ax, key in zip(axes.flat, keys):
        values = data[key]
        use_log = log and key != "vpinch_fs" and (np.any(values > 0) or ax.get_yscale() == "log")
        plotted = np.where(values > 0, values, np.nan) if use_log else values
        ax.plot(data["rho_grid"], plotted, label=label, **plot_kwargs)
        ax.set_yscale("log" if use_log else "linear")
        ax.set_xlabel(r"$\rho_{pol,norm}$")
        ax.set_ylabel(_transport_label(key, dimensional))
        ax.set_title(key)
        ax.grid(alpha=.3)
        if limits and key in limits:
            ax.set_ylim(*limits[key])
        if label is not None:
            ax.legend()
    return fig, axes, data


def _transport_colorbar_ticks(bounds, log):
    lower, upper = np.power(10., bounds) if log else bounds
    if log:
        locator = LogLocator(subs=(1, 2, 5) if upper / lower < 100 else (1,), numticks=6)
    else:
        locator = MaxNLocator(nbins=5)
    ticks = locator.tick_values(lower, upper)
    ticks = ticks[(ticks >= lower) & (ticks <= upper)]
    if ticks.size < 2:
        ticks = MaxNLocator(nbins=4).tick_values(lower, upper)
        ticks = ticks[(ticks >= lower) & (ticks <= upper)]
    return ticks, [f"{value:g}" for value in ticks]


def plot_transport_2d(solution, *, coefficients=None, axes=None, effective=True, dimensional=True,
                      log=True, limits=None, n_levels=80, cmap=None, figsize=None):
    """Plot nodal transport with local topology; return (figure, axes, data).

    ``limits`` are physical/normalized bounds, including for logarithmic plots.
    Nonpositive vertices are omitted from log plots; all-zero fields use linear
    scale. The returned data are unchanged by display masking.
    """
    data = solution.transport_1d.coefficient_profiles(view="simple", effective=effective, dimensional=dimensional)
    prep_ops.ensure_connectivity_big(solution)
    connectivity = solution.mesh.geometry.connectivity_big
    fig, axes, keys = _transport_axes(data, coefficients, axes, figsize)
    for ax, key in zip(axes.flat, keys):
        values = np.asarray(data[key], dtype=float)
        use_log = log and key != "vpinch_fs" and np.any(np.isfinite(values) & (values > 0))
        valid = np.isfinite(values) & ((values > 0) if use_log else True)
        triangles = connectivity[valid[connectivity].all(axis=1)]
        if not triangles.size:
            ax.set_title(_transport_label(key, dimensional))
            ax.text(.5, .5, "No positive triangles" if use_log else "No finite triangles",
                    ha="center", va="center", transform=ax.transAxes)
            continue
        bounds = (limits or {}).get(key)
        if use_log:
            positive = values[valid]
            lower, upper = bounds or (None, None)
            lower = positive.min() if lower is None else lower
            upper = positive.max() if upper is None else upper
            if lower <= 0 or upper < lower:
                raise ValueError("Logarithmic transport limits require 0 < lower <= upper")
            if lower == upper:
                lower, upper = lower / 1.1, upper * 1.1
            bounds = (np.log10(lower), np.log10(upper))
        elif key == "vpinch_fs" and bounds is None:
            peak = np.max(np.abs(values[valid])) or 1.0
            bounds = (-peak, peak)
        else:
            lower, upper = bounds or (None, None)
            lower = values[valid].min() if lower is None else lower
            upper = values[valid].max() if upper is None else upper
            if lower == upper:
                padding = .05 * abs(lower) or 1.0
                lower, upper = lower - padding, upper + padding
            bounds = (lower, upper)
        ticks, tick_labels = _transport_colorbar_ticks(bounds, use_log)
        solution.mesh.plot.full(np.ma.masked_where(~valid, values), ax=ax, connectivity=triangles,
                                log=use_log, limits=bounds, n_levels=n_levels,
                                ticks=ticks, tick_labels=tick_labels,
                                label=_transport_label(key, dimensional),
                                cmap=cmap or (SIGNED_CMAP if key == "vpinch_fs" else POSITIVE_CMAP))
    return fig, axes, data
