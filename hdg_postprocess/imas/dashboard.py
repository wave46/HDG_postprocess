"""Time-linked previews for IMAS inputs and completed HDG solutions."""

import asyncio
from dataclasses import dataclass
from io import BytesIO
from itertools import product
from pathlib import Path
import re
import warnings

import h5py
import numpy as np

from ..api import load_reference_element, load_solution
from ..core.solution.preparation import ensure_connectivity_big
from .catalog import read_imas_line_density, read_imas_summary
from ..imas_export.reader import plot_field_2d


@dataclass
class CoreProfileSeries:
    label: str
    time: np.ndarray
    profiles: list


def load_core_profiles(uri, *, label, occurrence=0, dd_version=None, window=None):
    """Load optional electron-density and temperature comparisons from an IDS."""
    import imas

    with imas.DBEntry(str(uri), "r", dd_version=dd_version) as entry:
        ids = entry.get("core_profiles", occurrence, lazy=True, autoconvert=False)
        time = np.array(ids.time.value, copy=True)
        if time.ndim != 1 or not time.size or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError(f"{label} requires finite, increasing profile timestamps")
        lo, hi = 0, len(time)
        if window is not None:
            lo = max(0, np.searchsorted(time, window[0], side="right") - 1)
            hi = min(len(time), np.searchsorted(time, window[1]) + 1)
        profiles = []
        for index in range(lo, hi):
            item = ids.profiles_1d[index]
            rho = np.array(item.grid.rho_pol_norm.value, copy=True)
            values = {}
            fields = {
                "density": item.electrons.density,
                "temperature": item.electrons.temperature,
                "ion_temperature": getattr(item, "t_i_average", None),
            }
            for name, field in fields.items():
                if field is not None and field.has_value and field.shape == rho.shape and rho.size:
                    values[name] = np.array(field.value, copy=True)
            neutrals = [np.asarray(particle.density.value) for particle in getattr(item, "neutral", ())
                        if particle.density.has_value and particle.density.shape == rho.shape and rho.size]
            if neutrals:
                values["neutral_density"] = np.sum(neutrals, axis=0)
            profiles.append((rho, values))
    return CoreProfileSeries(label, time[lo:hi], profiles)


_SIGNALS = {
    "Line density": "simulation_parameters/physics/n_li",
    "Puff": "simulation_parameters/physics/puff",
    "Heating": "diagnostics/summary/external_sources/energy/total_heating",
}
_TRACE_LABELS = {
    "Line density": "Line density [m⁻²]", "Puff": "Puff [particles/s]",
    "Axis ne": "Axis nₑ [m⁻³]", "Axis Te": "Axis Tₑ [eV]",
    "Heating": "Heating [W]",
}
_FIELDS = {
    "n": ("Electron density [m⁻³]", b"rho", "density", "ne_fs"),
    "nn": ("Neutral density [m⁻³]", b"rhon", "neutral_density", None),
    "ti": ("Ion temperature [eV]", b"Ti", "ion_temperature", "ti_fs"),
    "te": ("Electron temperature [eV]", b"Te", "temperature", "te_fs"),
}
_TRANSPORT = {
    "d_fs": "Particle diffusivity", "nu_mom_fs": "Momentum diffusivity",
    "chi_i_fs": "Ion heat diffusivity", "chi_e_fs": "Electron heat diffusivity",
    "vpinch_fs": "Particle pinch velocity",
}
_SOLUTION_NAME = re.compile(r"_([0-9]{4,})\.h5$")


def _scalar(h5, path):
    item = h5.get(path)
    if item is None:
        return np.nan
    return float(np.asarray(item[()]).item())


class SolutionSeries:
    """Index completed time-series files by physical time without loading their fields."""

    def __init__(self, directory, *, sample_axis=False, legacy_reference=None):
        self.directory = Path(directory)
        self.sample_axis = sample_axis
        self.legacy_reference = legacy_reference
        self._files = {}

    def scan(self):
        rows = {}
        for path in sorted(self.directory.glob("Sol*.h5")):
            step_label = _SOLUTION_NAME.search(path.name)
            if step_label is None:
                continue
            try:
                stat = path.stat()
                signature = stat.st_mtime_ns, stat.st_size
                known = self._files.get(path)
                if known is None or known[0] != signature:
                    with h5py.File(path, "r") as h5:
                        if "mesh/T" not in h5 or "solution" not in h5:
                            continue
                        seconds = _scalar(h5, "simulation_parameters/time/Current_time_seconds")
                        if not np.isfinite(seconds):
                            continue
                        step = _scalar(h5, "simulation_parameters/time/Current_time_step_number")
                        continuation_start = int(step_label[1]) == 0 and step > 0
                        signals = {name: _scalar(h5, key) for name, key in _SIGNALS.items()}
                        signals["Feedback time"] = _scalar(
                            h5, "simulation_parameters/physics/feedback_derivative/measurement_time_seconds",
                        )
                        if _scalar(h5, "simulation_parameters/physics/feedback_derivative/initialized") == 0:
                            signals["Feedback time"] = np.nan
                        signals["Line density time"] = signals["Feedback time"]
                        if not np.isfinite(signals["Line density"]):
                            signals["Line density"] = _scalar(h5, "diagnostics/density_chord/full_integral_m-2")
                            signals["Line density time"] = _scalar(
                                h5, "diagnostics/density_chord/measurement_time_seconds",
                            )
                        axis = h5["magnetic/axis"][:].ravel() if "magnetic/axis" in h5 else ()
                    if self.sample_axis and len(axis) == 2:
                        try:
                            sample = _read_solution(path, self.legacy_reference).sample.point(*axis, ["n", "te"])
                            signals.update({"Axis ne": sample["n"], "Axis Te": sample["te"]})
                        except (OSError, ValueError, KeyError, RuntimeError, NotImplementedError):
                            # Older solutions may lack the interpolation metadata or the magnetic axis.
                            pass
                    self._files[path] = signature, seconds, signals, continuation_start
                _, seconds, signals, continuation_start = self._files[path]
                # Prefer the accepted solution if the continuation rewrote its state at startup.
                if seconds not in rows or not continuation_start:
                    rows[seconds] = path, signals
            except (OSError, ValueError):
                # The writer can still be closing this file. Retry at the next refresh.
                continue
        return [(time, *rows[time]) for time in sorted(rows)]


def _read_solution(path, legacy_reference):
    solution = load_solution(path)
    if solution.mesh.metadata.reference_element is None and legacy_reference is not None:
        if isinstance(legacy_reference, (str, Path)):
            legacy_reference = load_reference_element(legacy_reference)
        solution.mesh.metadata.reference_element = legacy_reference
    return solution


def _panels(count, columns=2):
    import matplotlib.pyplot as plt

    columns = min(columns, count)
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(5 * columns, 3.9 * rows),
                               layout="constrained")
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    return figure, axes.ravel()[:count]


def _snapshot_profiles(seconds, profiles, solution, fields):
    figure, axes = _panels(len(fields))
    transport_axes, transport_fields = [], []
    has_transport = solution is not None and solution.transport_1d.available
    has_reduced_profiles = has_transport and all(
        getattr(solution.transport_1d, name) is not None for name in ("U_fs", "Q_rad_fs", "shell_weight")
    )
    derived = (solution.transport_1d.derived_profiles() if has_reduced_profiles
               and any(key in _FIELDS and _FIELDS[key][3] is not None for key in fields) else {})
    for ax, key in zip(axes, fields):
        if key in _TRANSPORT:
            if has_transport:
                transport_axes.append(ax)
                transport_fields.append(key)
            else:
                ax.set_title(_TRANSPORT[key])
                ax.text(.5, .5, "No saved 1D transport", ha="center", transform=ax.transAxes)
            continue
        label, physical, reference, saved = _FIELDS[key]
        if solution is not None and physical in solution.metadata.indices.physical:
            if saved in derived:
                rho = derived["rho_grid"]
                keep = (solution.transport_1d.shell_weight > 0) & (rho >= 0) & (rho <= 1)
                rho, values = rho[keep], derived[saved][keep]
            else:
                rho = np.linspace(0.04, 0.99, 48)
                values = solution.flux_surface.average(key, rho, width=0.025)
            ax.plot(rho, values, ".-", label="HDG")
        for entry in profiles:
            if not len(entry.time) or not entry.time[0] <= seconds <= entry.time[-1]:
                continue
            index = int(np.argmin(np.abs(entry.time - seconds)))
            rho, values = entry.profiles[index]
            if reference in values:
                ax.plot(rho, values[reference], "o--", ms=2,
                        label=f"{entry.label} · {entry.time[index]:.7g} s")
        ax.set(xlabel="Normalized poloidal flux radius", ylabel=label, xlim=(0, 1))
        if ax.lines:
            ax.legend(fontsize="small")
        else:
            ax.text(.5, .5, "No profile at this time", ha="center", transform=ax.transAxes)
    if transport_fields:
        solution.plot.transport_profiles(coefficients=transport_fields, axes=transport_axes,
                                         label="HDG", marker=".", markersize=2)
        for ax, key in zip(transport_axes, transport_fields):
            ax.set_title(_TRANSPORT[key])
    figure.suptitle(f"1D profiles · {seconds:.9g} s")
    return figure


def _rz_overview(seconds, equilibrium, solution, fields, columns, wall, heating_file):
    index = int(np.argmin(np.abs(equilibrium.time - seconds)))
    eq_time = equilibrium.time[index]
    flux, level = equilibrium.fields["psi"][index], equilibrium.psi_sep[index]
    contour = {"psi": flux, "level": level} if flux.min() < level < flux.max() else None
    if solution is None:
        fields = ("psi", "Bphi") + (("heating",) if heating_file is not None else ())
    figure, axes = _panels(len(fields), columns)
    physical = connectivity = None
    for ax, key in zip(axes, fields):
        if key == "mesh":
            solution.mesh.plot.full(ax=ax, linewidth=0.28)
            ax.set_title("HDG mesh")
        elif key in ("psi", "Bphi"):
            title, label = ("Input poloidal flux", "Source flux units") if key == "psi" else ("Toroidal field", "T")
            artist, _ = plot_field_2d(ax, r=equilibrium.r, z=equilibrium.z, field=equilibrium.fields[key][index],
                                      title=f"{title} · {eq_time:.7g} s", label=label,
                                      cmap="viridis", separatrix=contour)
            figure.colorbar(artist, ax=ax, label=label)
        elif key == "heating":
            with h5py.File(heating_file, "r") as source:
                clocks = source["time"][:]
                i = int(np.argmin(np.abs(clocks - seconds)))
                field = source["heating/ions"][i] + source["heating/electrons"][i]
                artist, _ = plot_field_2d(ax, r=source["grid/r"][:], z=source["grid/z"][:], field=field,
                                          title=f"Input heating · {clocks[i]:.7g} s", label="W/m³", cmap="magma")
            figure.colorbar(artist, ax=ax, label="W/m³")
        else:
            label, name, _, _ = _FIELDS[key]
            if name not in solution.metadata.indices.physical:
                ax.set_title(f"{label} unavailable")
                continue
            if physical is None:
                ensure_connectivity_big(solution)
                connectivity = solution.mesh.derived_geometry.connectivity_big
                physical = solution.fields.physical("simple")
            data = physical[:, solution.metadata.indices.physical[name]]
            solution.mesh.plot.full(data, ax=ax, label=label, connectivity=connectivity, n_levels=32)
            ax.set_title(label)
        for outline in wall:
            ax.plot(outline[:, 0], outline[:, 1], color="0.35", lw=0.7)
    figure.suptitle(f"2D overview · {seconds:.9g} s")
    return figure


def frame_figures(seconds, equilibrium, profiles=(), *, solution_path=None, legacy_reference=None,
                  heating_file=None, profile_fields=("n", "te", "ti", "nn"),
                  map_fields=("n", "nn", "ti", "te", "mesh"), map_columns=2, wall=()):
    """Render the selected profiles and R–Z panels for one physical time."""
    solution = _read_solution(solution_path, legacy_reference) if solution_path is not None else None
    figures = []
    if profile_fields:
        figures.append(_snapshot_profiles(seconds, profiles, solution, profile_fields))
    if map_fields or solution is None:
        figures.append(_rz_overview(seconds, equilibrium, solution, map_fields, map_columns, wall, heating_file))
    return figures


def _axis_references(profiles):
    references = {"Axis ne": {}, "Axis Te": {}}
    for entry in profiles:
        for label, name in (("Axis ne", "density"), ("Axis Te", "temperature")):
            values = [values[name][0] if rho.size and abs(rho[0]) < 1e-8 and name in values else np.nan
                      for rho, values in entry.profiles]
            if np.isfinite(values).any():
                references[label][entry.label] = entry.time, values
    return references


def load_imas_comparisons(*, profiles=(), summaries=(), interferometers=(), window=None,
                          density_scale=1.0, gas_scale=1.0):
    """Load selected reference series without changing the solver inputs."""
    core_profiles, traces = [], {"Line density": {}, "Puff": {}, "Heating": {}}
    for entry in profiles:
        try:
            core_profiles.append(load_core_profiles(entry.uri, label=entry.title, window=window,
                                                    **entry.options))
        except ValueError as exc:
            warnings.warn(f"Skipping {entry.title} profiles: {exc}", stacklevel=2)
    for entry in summaries:
        signals = read_imas_summary(entry)
        if "Puff" in signals:
            time, values = signals["Puff"]
            traces["Puff"][entry.title] = time, values * gas_scale
        for label in ("Heating", "Ohmic power", "Additional power"):
            if label in signals:
                traces["Heating"][f"{entry.title} · {label}"] = signals[label]
                break
    for entry in interferometers:
        for channel, (time, values) in read_imas_line_density(entry).items():
            traces["Line density"][f"{entry.title} · {channel}"] = time, values * density_scale
    return core_profiles, traces


def _reference_window(time, values, window):
    """Keep actual samples visible and interpolate the two displayed edges."""
    time, values = np.asarray(time), np.asarray(values)
    if window is None:
        return time, values, None
    if not time.size or time[-1] < window[0] or time[0] > window[1]:
        return (), (), None
    lo, hi = max(window[0], time[0]), min(window[1], time[-1])
    visible = np.unique(np.r_[lo, time[(time > lo) & (time < hi)], hi])
    return visible, np.interp(visible, time, values), np.flatnonzero(np.isin(visible, time)).tolist()


def plot_imas_time_overview(selections):
    """Plot source coverage and suggest the widest overlapping time window."""
    import matplotlib.pyplot as plt

    figure, (density, power) = plt.subplots(2, 1, sharex=True, figsize=(9, 4.5), layout="constrained")
    equilibria = [item.time_range for item in selections if item.ids == "equilibrium" and item.time_range]
    density_times, power_times = [], []
    for item in selections:
        if item.ids == "interferometer":
            for channel, (time, values) in read_imas_line_density(item).items():
                density.plot(time, values, label=f"{item.title} · {channel}")
                density_times.append((time.min(), time.max()))
        elif item.ids == "summary":
            signals = read_imas_summary(item)
            for name in ("Heating", "Additional power", "Ohmic power", "LH power"):
                if name in signals:
                    time, values = signals[name]
                    power.plot(time, values / 1e6, label=f"{item.title} · {name}")
                    if time.size:
                        power_times.append((time.min(), time.max()))
                    break

    coverage = [ranges for ranges in (equilibria, density_times, power_times) if ranges]
    overlaps = []
    if coverage:
        for intervals in product(*coverage):
            start = max(start for start, _ in intervals)
            stop = min(stop for _, stop in intervals)
            if start < stop:
                overlaps.append((float(start), float(stop)))
    window = max(overlaps, key=lambda span: span[1] - span[0], default=None)
    for ax, label in ((density, "Line-integrated density [m⁻²]"), (power, "Input power [MW]")):
        ax.set_ylabel(label)
        if ax.lines:
            ax.legend(fontsize="small")
        else:
            ax.text(0.5, 0.5, "No available trace", ha="center", transform=ax.transAxes)
        if window is not None:
            ax.axvspan(*window, alpha=0.1, color="tab:blue")
        ax.grid(alpha=0.2)
    power.set_xlabel("Time [s]")
    return figure, window


def plot_time_traces(figure, signals, selected, *, references=None, keys=None, time_window=None):
    """Plot saved HDG samples and reference curves on shared physical time axes."""
    references = references or {}
    keys = list(dict.fromkeys((*signals, *references))) if keys is None else list(keys)
    figure.clear()
    figure.set_size_inches(10, max(2.5, 1.85 * len(keys)))
    axes = figure.subplots(max(1, len(keys)), sharex=True, squeeze=False)[:, 0]
    for ax, name in zip(axes, keys):
        if name in signals:
            time, values = signals[name]
            style = "steps-post" if name == "Puff" else "default"
            ax.plot(time, values, ".-", drawstyle=style, label="HDG")
        for label, (time, values) in references.get(name, {}).items():
            time, values, markers = _reference_window(time, values, time_window)
            if len(time):
                ax.plot(time, values, ".--", linewidth=1, ms=3, markevery=markers, label=label)
        if ax.lines:
            ax.legend(loc="best", fontsize="small")
        else:
            ax.text(.5, .5, "Waiting for data", ha="center", transform=ax.transAxes)
        ax.set_ylabel(_TRACE_LABELS.get(name, name))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    for ax in axes:
        ax.axvline(selected, color="0.35", lw=1, ls="--")
        ax.grid(alpha=0.2)
    if time_window is not None:
        axes[-1].set_xlim(*time_window)
    axes[-1].ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[-1].set_xlabel("Time [s]")
    return axes


def solution_traces(rows):
    """Build 0D traces from rows returned by SolutionSeries.scan()."""
    if not rows:
        return {}
    times = np.asarray([row[0] for row in rows])
    feedback_time = np.array([row[2].get("Feedback time", np.nan) for row in rows])
    clock = np.where(np.isfinite(feedback_time), feedback_time, times)
    density_time = np.array([row[2].get("Line density time", row[2].get("Feedback time", np.nan)) for row in rows])
    density_clock = np.where(np.isfinite(density_time), density_time, times)
    signals = {}
    for label in _TRACE_LABELS:
        values = np.asarray([row[2].get(label, np.nan) for row in rows])
        if not np.isfinite(values).any():
            continue
        if label == "Puff":
            # An accepted solution records the control used from the start of its step.
            keep = np.r_[np.diff(clock) > 0, True]
            start, held = clock[keep], values[keep]
            signals[label] = np.r_[start, times[-1]], np.r_[held, held[-1]]
        else:
            signals[label] = (density_clock if label == "Line density" else times), values
    return signals


def notebook_figure_canvas(figure, *, toolbar_visible=True):
    """Create an ipympl canvas that also accepts older notebook event messages."""
    from ipympl.backend_nbagg import Canvas, FigureManager

    class DashboardCanvas(Canvas):
        def handle_event(self, event):
            # Some widget frontends omit mouse state that Matplotlib's mouse handler expects.
            if event["type"] in (
                "button_press", "button_release", "dblclick", "figure_enter",
                "figure_leave", "motion_notify", "scroll",
            ) and ("modifiers" not in event or "buttons" not in event):
                event = {"modifiers": [], "buttons": 0, **event}
            return super().handle_event(event)

    canvas = FigureManager(DashboardCanvas(figure), 0).canvas
    canvas.toolbar_visible = toolbar_visible
    canvas.header_visible = False
    return canvas


def time_dashboard(equilibrium, profiles=(), *, solution_directory=None, traces=None,
                   legacy_reference=None, heating_file=None, refresh_seconds=None, references=None,
                   wall=(), replay_traces=None):
    """Return a notebook dashboard with a slider and clickable time-trace plot.

    Set refresh_seconds to follow new solutions while the notebook kernel is running.
    Pass replay_traces to display the full 0D history alongside retained snapshots.
    """
    from IPython.display import Image, display
    import ipywidgets as widgets
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt

    trace_figure = Figure(figsize=(10, 3.2), layout="constrained")
    canvas = notebook_figure_canvas(trace_figure, toolbar_visible=False)
    slider = widgets.IntSlider(description="Frame", continuous_update=False)
    selection = widgets.Label()
    output = widgets.Output()
    refresh = widgets.Button(description="Refresh")
    stop = widgets.Button(description="Stop refresh", disabled=refresh_seconds is None)
    live = solution_directory is not None
    if isinstance(legacy_reference, (str, Path)):
        legacy_reference = load_reference_element(legacy_reference)
    series = (SolutionSeries(solution_directory, sample_axis=replay_traces is None,
                             legacy_reference=legacy_reference) if live else None)
    rows = series.scan() if series else []
    comparisons = _axis_references(profiles)
    for name, curves in (references or {}).items():
        comparisons.setdefault(name, {}).update(curves)
    for name, values in (traces or {}).items():
        comparisons.setdefault(name, {})["Input"] = values
    available = tuple(dict.fromkeys((*(_TRACE_LABELS if live else ()), *comparisons)))
    trace_fields = widgets.SelectMultiple(
        options=[(_TRACE_LABELS.get(key, key), key) for key in available],
        value=tuple(key for key in available if live or comparisons[key]),
        description="0D traces", rows=max(2, min(len(available), 5)),
    )
    profile_fields = widgets.SelectMultiple(
        options=[(info[0], key) for key, info in _FIELDS.items()]
                + [(label, key) for key, label in _TRANSPORT.items()],
        value=("n", "te", "ti", "nn", "d_fs", "chi_i_fs", "chi_e_fs", "vpinch_fs") if live else ("n", "te"),
        description="1D profiles", rows=5,
    )
    map_fields = widgets.SelectMultiple(
        options=[(info[0], key) for key, info in _FIELDS.items()] + [("Mesh", "mesh")],
        value=("n", "nn", "ti", "te", "mesh"), description="2D panels", rows=5,
    )
    map_columns = widgets.BoundedIntText(value=2, min=1, max=4, description="2D columns")
    active_times = np.asarray([row[0] for row in rows]) if rows else equilibrium.time
    slider.max = len(active_times) - 1
    if rows and replay_traces is not None:
        slider.value = slider.max

    def draw_traces(_=None):
        time = float(active_times[slider.value])
        signals = solution_traces(rows) if replay_traces is None else replay_traces
        limits = None
        if rows:
            start, end = active_times[[0, -1]]
            margin = max(0.02 * (end - start), 1e-4)
            limits = (start - margin, end + margin)
        plot_time_traces(trace_figure, signals, time, references=comparisons, keys=trace_fields.value,
                         time_window=limits)
        canvas.draw_idle()

    def draw(_=None):
        time = float(active_times[slider.value])
        path = rows[slider.value][1] if rows else None
        draw_traces()
        selection.value = f"{time:.9g} s" + (f" · {path.name}" if path else " · IMAS input")
        with output:
            output.clear_output(wait=True)
            try:
                for figure in frame_figures(time, equilibrium, profiles, solution_path=path,
                                            legacy_reference=legacy_reference, heating_file=heating_file,
                                            profile_fields=profile_fields.value, map_fields=map_fields.value,
                                            map_columns=map_columns.value, wall=wall):
                    image = BytesIO()
                    figure.savefig(image, format="png", dpi=90, bbox_inches="tight")
                    plt.close(figure)
                    display(Image(data=image.getvalue()))
            except (OSError, ValueError, KeyError) as exc:
                print(f"Unable to render this frame: {exc}")

    def click(event):
        if event.inaxes is not None and event.xdata is not None:
            slider.value = int(np.argmin(np.abs(active_times - event.xdata)))

    def update(_=None):
        nonlocal rows, active_times
        if series is None:
            return
        updated = series.scan()
        if updated == rows:
            return
        selected = active_times[slider.value]
        follow_latest = slider.value == slider.max
        rows = updated
        active_times = np.asarray([row[0] for row in rows]) if rows else equilibrium.time
        slider.unobserve(draw, names="value")
        slider.max = len(active_times) - 1
        slider.value = slider.max if follow_latest else int(np.argmin(np.abs(active_times - selected)))
        slider.observe(draw, names="value")
        draw()

    async def poll():
        while True:
            await asyncio.sleep(refresh_seconds)
            update()

    canvas.mpl_connect("button_press_event", click)
    trace_fields.observe(draw_traces, names="value")
    for control in (slider, profile_fields, map_fields, map_columns):
        control.observe(draw, names="value")
    refresh.on_click(update)
    if refresh_seconds is not None and series is not None:
        task = asyncio.get_running_loop().create_task(poll())

        def stop_polling(_):
            task.cancel()
            stop.disabled = True

        stop.on_click(stop_polling)
    draw()
    choices = (trace_fields, profile_fields, map_fields, map_columns) if live else (trace_fields, profile_fields)
    controls = widgets.HBox((slider, selection, refresh, stop))
    return widgets.VBox((controls, widgets.HBox(choices), canvas, output))
