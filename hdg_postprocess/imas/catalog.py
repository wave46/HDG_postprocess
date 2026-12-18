"""Discover relevant IDS occurrences in user-supplied IMAS entries."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


_SUMMARY_FIELDS = {
    "Puff": "gas_injection_rates.total.value",
    "Ohmic power": "global_quantities.power_ohm.value",
    "Additional power": "heating_current_drive.power_additional.value",
    "LH power": "heating_current_drive.power_lh.value",
}
_INPUT_IDS = ("equilibrium", "wall", "interferometer", "core_profiles", "summary")


@dataclass(frozen=True)
class IMASSelection:
    """An IDS occurrence identified within a user-supplied shot catalog."""

    uri: str
    run: int
    label: str
    ids: str
    occurrence: int
    dd_version: Optional[str]
    available: Tuple[str, ...] = ()
    time_range: Optional[Tuple[float, float]] = None

    @property
    def title(self):
        return f"{self.label} · run {self.run} · occurrence {self.occurrence}"

    @property
    def options(self):
        return {"occurrence": self.occurrence, "dd_version": self.dd_version}


def _has_value(node):
    return node is not None and node.has_value


def _node(ids, path):
    for name in path.split("."):
        ids = getattr(ids, name, None)
        if ids is None:
            break
    return ids


def _available(ids_name, ids):
    if ids_name == "interferometer":
        return tuple(str(channel.identifier) for channel in ids.channel if channel.n_e_line.data.has_value)
    if ids_name == "summary":
        return tuple(name for name, path in _SUMMARY_FIELDS.items() if _has_value(_node(ids, path)))
    if ids_name == "wall":
        return tuple(str(description.type.name) for description in ids.description_2d
                     if _has_value(description.type.name))
    if ids_name == "core_profiles" and len(ids.profiles_1d):
        frames = {0, len(ids.profiles_1d) // 2, len(ids.profiles_1d) - 1}
        filled = set()
        for index in frames:
            profile = ids.profiles_1d[index]
            for name, path in (("ne", "electrons.density"), ("Te", "electrons.temperature"),
                               ("Ti", "t_i_average"), ("Zeff", "zeff")):
                if _has_value(_node(profile, path)):
                    filled.add(name)
            if any(_has_value(_node(neutral, "density")) for neutral in getattr(profile, "neutral", ())):
                filled.add("n_n")
        return tuple(sorted(filled))
    return ()


def inspect_imas_entries(entries, *, ids_names=_INPUT_IDS, occurrence=None):
    """List supported IDSs, occurrences and available signals for supplied entry URIs.

    Each entry is a mapping with uri, run, label, and optionally dd_version. Entries
    are supplied by the caller so this works with local files and accessible IMAS
    stores without guessing the layout or scanning other shots.
    """
    import imas

    selections = []
    for source in entries:
        uri, version = str(source["uri"]), source.get("dd_version")
        with imas.DBEntry(uri, "r", dd_version=version) as entry:
            for name in ids_names:
                for index in entry.list_all_occurrences(name):
                    if occurrence is not None and occurrence != index:
                        continue
                    ids = entry.get(name, index, lazy=True, autoconvert=False)
                    time = np.asarray(ids.time.value)
                    window = (float(time.min()), float(time.max())) if time.size else None
                    selections.append(IMASSelection(uri, source["run"], source["label"], name, int(index),
                                                    version, _available(name, ids), window))
    return selections


def inspect_imas_database(root, *, database, shot, version=3, run=None, occurrence=None):
    """Inspect one shot in an HDF5 tree rooted at database/version/shot/run."""
    shot_dir = Path(root).expanduser().resolve() / database / str(version) / str(shot)
    if not shot_dir.is_dir():
        raise FileNotFoundError(f"IMAS shot directory does not exist: {shot_dir}")
    runs = sorted((path for path in shot_dir.iterdir()
                   if path.name.isascii() and path.name.isdecimal() and (path / "master.h5").is_file()),
                  key=lambda path: int(path.name))
    if run is not None:
        runs = [path for path in runs if int(path.name) == run]
    if not runs:
        raise FileNotFoundError(f"No matching HDF5 IMAS run in {shot_dir}" +
                                (f" for run {run}" if run is not None else ""))
    entries = [{"uri": f"imas:hdf5?path={path}", "run": int(path.name), "label": database} for path in runs]
    return inspect_imas_entries(entries, occurrence=occurrence)


def imas_picker(selections, ids, *, description=None, run=None, occurrence=0,
                signal=None, multiple=False):
    """Build a notebook picker from the inventory. Missing optional IDSs produce empty choices."""
    import ipywidgets as widgets

    matches = [item for item in selections if item.ids == ids and (signal is None or signal in item.available)]
    options = [(item.title + (f" · {', '.join(item.available)}" if item.available else ""), item)
               for item in matches]
    label = description or ids
    if multiple:
        return widgets.SelectMultiple(options=options, value=tuple(matches), description=label,
                                      rows=max(2, min(len(options), 5)), layout=widgets.Layout(width="95%"))
    value = next((item for item in matches if item.run == run and item.occurrence == occurrence), None)
    if value is None and matches:
        value = matches[0]
    return widgets.Dropdown(options=[("Select an IMAS occurrence", None), *options],
                            value=value, description=label, layout=widgets.Layout(width="95%"))


def read_imas_summary(selection):
    """Read available gas and heating time traces from a summary occurrence."""
    import imas

    with imas.DBEntry(selection.uri, "r", dd_version=selection.dd_version) as entry:
        ids = entry.get("summary", selection.occurrence, lazy=True, autoconvert=False)
        time = np.array(ids.time.value)
        signals = {}
        for name, path in _SUMMARY_FIELDS.items():
            field = _node(ids, path)
            if _has_value(field) and field.shape == time.shape:
                signals[name] = time, np.array(field.value)
    if "Ohmic power" in signals and "Additional power" in signals:
        signals["Heating"] = time, signals["Ohmic power"][1] + signals["Additional power"][1]
    return signals


def read_imas_line_density(selection):
    """Read line-density traces on their original time axes and pass convention."""
    import imas

    signals = {}
    with imas.DBEntry(selection.uri, "r", dd_version=selection.dd_version) as entry:
        ids = entry.get("interferometer", selection.occurrence, lazy=True, autoconvert=False)
        for channel in ids.channel:
            signal = channel.n_e_line
            time = np.array(signal.time.value if signal.time.has_value else ids.time.value)
            density = np.array(signal.data.value)
            if time.ndim == 1 and time.size and density.shape == time.shape and np.isfinite(time).all():
                signals[str(channel.identifier)] = time, density
    return signals


def load_imas_wall(selection, *, description_index=0):
    """Read limiter outlines for overlay on an equilibrium or a saved solution."""
    return [outline for _, outline in load_imas_wall_surfaces(selection, description_index=description_index)]


def load_imas_wall_surfaces(selection, *, description_index=0):
    """Return the names and R–Z outlines of the selected limiter units."""
    import imas

    with imas.DBEntry(selection.uri, "r", dd_version=selection.dd_version) as entry:
        wall = entry.get("wall", selection.occurrence, lazy=True, autoconvert=False)
        if not 0 <= description_index < len(wall.description_2d):
            raise ValueError(f"No wall description_2d[{description_index}]")
        surfaces = []
        for unit in wall.description_2d[description_index].limiter.unit:
            if not (unit.outline.r.has_value and unit.outline.z.has_value):
                continue
            outline = np.column_stack((unit.outline.r.value, unit.outline.z.value))
            if not len(outline):
                continue
            closed = getattr(unit, "closed", None)
            if _has_value(closed) and int(closed) == 1 and not np.allclose(outline[0], outline[-1], atol=1e-8, rtol=0):
                outline = np.vstack((outline, outline[0]))
            surfaces.append((str(unit.name), outline))
    if not surfaces:
        raise ValueError("The chosen wall has no limiter outlines")
    return surfaces


def read_imas_zeff(selection, window):
    """Return the simulation's core-volume-averaged effective-charge history."""
    import imas

    from .input import _select_frames

    with imas.DBEntry(selection.uri, "r", dd_version=selection.dd_version) as entry:
        ids = entry.get("core_profiles", selection.occurrence, lazy=True, autoconvert=False)
        time = np.array(ids.time.value)
        keep = _select_frames(time, window, None)
        values = []
        integrate = getattr(np, "trapezoid", None) or np.trapz
        for index in range(keep.start, keep.stop):
            profile = ids.profiles_1d[index]
            rho, volume, zeff = map(lambda leaf: np.asarray(leaf.value),
                                    (profile.grid.rho_pol_norm, profile.grid.volume, profile.zeff))
            if (rho.size < 2 or not (rho.shape == volume.shape == zeff.shape)
                    or not np.allclose(rho[[0, -1]], [0, 1]) or not np.isclose(volume[0], 0)
                    or not np.isfinite(volume).all() or np.any(np.diff(volume) <= 0)
                    or not np.isfinite(zeff).all() or np.any(zeff < 1)):
                raise ValueError(f"Zeff requires a finite axis-to-LCFS volume grid at {time[index]:g} s")
            values.append(integrate(zeff, x=volume) / volume[-1])
    return time[keep], np.asarray(values)
