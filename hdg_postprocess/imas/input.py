"""Prepare rectangular equilibria and input files for a 2D HDG cold start."""

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import shlex
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Optional

import h5py
import numpy as np


_IDS_FIELDS = {
    "psi": "psi", "Bphi": "b_field_phi",
    "Br": "b_field_r", "Bz": "b_field_z", "Jtor": "j_phi",
}
_REQUIRED_FIELDS = ("psi", "Bphi")
_COCOS = (*range(1, 9), *range(11, 19))


@dataclass
class EquilibriumInput:
    """Dimensional arrays in HDG order (time, Z, R), in the source convention."""

    time: np.ndarray
    r: np.ndarray
    z: np.ndarray
    psi_sep: np.ndarray
    fields: dict
    cocos: Optional[int] = None
    psi_axis: Optional[np.ndarray] = None
    axis_rz: Optional[np.ndarray] = None

    def __post_init__(self):
        _axis(self.time, "Equilibrium time", 1)
        _axis(self.r, "R")
        _axis(self.z, "Z")
        if self.r[0] <= 0:
            raise ValueError("The equilibrium requires positive cylindrical radius")
        if self.psi_sep.shape != self.time.shape or not np.isfinite(self.psi_sep).all():
            raise ValueError("psiSep must contain one finite value per frame")
        shape = (self.time.size, self.z.size, self.r.size)
        for name in _REQUIRED_FIELDS:
            if name not in self.fields:
                raise ValueError(f"Missing equilibrium field {name}")
        if ("Br" in self.fields) != ("Bz" in self.fields):
            raise ValueError("Br and Bz must be supplied together")
        for name, values in self.fields.items():
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite with shape {shape} (time, Z, R)")
        if self.cocos is not None and (
            not isinstance(self.cocos, (int, np.integer)) or self.cocos not in _COCOS
        ):
            raise ValueError("COCOS must be an integer in 1–8 or 11–18")


def _axis(values, label, minimum=2):
    if (values.ndim != 1 or values.size < minimum or not np.isfinite(values).all()
            or np.any(np.diff(values) <= 0)):
        raise ValueError(f"{label} must have at least {minimum} finite, increasing coordinates")


def _select_frames(time, window, frame):
    _axis(time, "Source time", 1)
    if frame is not None:
        if window is not None:
            raise ValueError("Choose either a time window or a fixed frame")
        if not isinstance(frame, (int, np.integer)) or not 0 <= frame < time.size:
            raise ValueError(f"Fixed frame must be an index from 0 to {time.size - 1}")
        return slice(frame, frame + 1)
    if window is None:
        return slice(0, time.size)
    start, stop = window
    if not time[0] <= start < stop <= time[-1]:
        raise ValueError("The equilibrium does not cover the requested time window")
    first = np.searchsorted(time, start, side="right") - 1
    last = np.searchsorted(time, stop, side="left")
    return slice(first, last + 1)


def load_imas_equilibrium(uri, *, occurrence=0, grid_index=0, dd_version=None,
                          window=None, frame=None, cocos=None):
    """Read the selected equilibrium IDS using its native data dictionary values.

    A time window keeps the samples bracketing both endpoints. A fixed frame is
    a zero-based index into the IDS. When given, cocos declares the convention
    of the supplied flux and fields. No convention conversion is applied here.
    """
    import imas

    if occurrence < 0 or grid_index < 0:
        raise ValueError("Occurrence and grid index must be nonnegative")
    with imas.DBEntry(str(uri), "r", dd_version=dd_version) as entry:
        ids = entry.get("equilibrium", occurrence, lazy=True, autoconvert=False)
        time = np.array(ids.time.value, copy=True)
        selection = _select_frames(time, window, frame)
        if len(ids.time_slice) != time.size:
            raise ValueError("Expected one equilibrium time_slice per IDS time")

        psi_sep, psi_axis, axis_rz = [], [], []
        fields = {}
        for index in range(selection.start, selection.stop):
            time_slice = ids.time_slice[index]
            if grid_index >= len(time_slice.profiles_2d):
                raise ValueError(f"No profiles_2d[{grid_index}] in frame {index}")
            profile = time_slice.profiles_2d[grid_index]
            if profile.grid_type.index.has_value and int(profile.grid_type.index) != 1:
                raise ValueError(f"profiles_2d[{grid_index}] must use a rectangular R–Z grid")
            r_frame = np.array(profile.grid.dim1.value, copy=True)
            z_frame = np.array(profile.grid.dim2.value, copy=True)
            if index == selection.start:
                r, z = r_frame, z_frame
            elif not (np.array_equal(r, r_frame) and np.array_equal(z, z_frame)):
                raise ValueError("Selected frames must share the same R and Z grid")

            present = {name for name, leaf in _IDS_FIELDS.items()
                       if getattr(profile, leaf).has_value}
            if index == selection.start:
                fields = {name: [] for name in _IDS_FIELDS if name in present}
            elif fields.keys() != present:
                raise ValueError("Selected frames must supply the same equilibrium fields")
            for name, series in fields.items():
                values = np.asarray(getattr(profile, _IDS_FIELDS[name]).value)
                if values.shape != (r.size, z.size):
                    raise ValueError(f"{name} in frame {index} must have shape (R, Z)")
                series.append(values.T.copy())
            quantities = time_slice.global_quantities
            boundary = quantities.psi_boundary
            if not boundary.has_value:
                raise ValueError(f"Missing psi_boundary in frame {index}")
            psi_sep.append(float(boundary))
            psi_axis.append(float(quantities.psi_axis) if quantities.psi_axis.has_value else np.nan)
            axis_rz.append([float(point) if point.has_value else np.nan
                            for point in (quantities.magnetic_axis.r, quantities.magnetic_axis.z)])

    return EquilibriumInput(time[selection], r, z, np.asarray(psi_sep),
                            {name: np.stack(series) for name, series in fields.items()}, cocos,
                            np.asarray(psi_axis), np.asarray(axis_rz))


def load_equilibrium_file(path, *, window=None, frame=None):
    """Load an external solver-format single-file equilibrium for the same preview."""
    with h5py.File(path, "r") as source:
        time = source["time"][:]
        selection = _select_frames(time, window, frame)
        equilibrium = source["equilibrium"]
        cocos = None
        if "cocos" in equilibrium:
            value = np.asarray(equilibrium["cocos"][()])
            if value.size != 1 or value.dtype.kind not in "iu":
                raise ValueError("The HDF5 cocos dataset must contain one integer")
            cocos = int(value.item())
        fields = {name: equilibrium[name][selection] for name in _IDS_FIELDS if name in equilibrium}
        psi_axis = equilibrium["psi_axis"][selection] if "psi_axis" in equilibrium else None
        axis_rz = equilibrium["axis_rz"][selection] if "axis_rz" in equilibrium else None
        return EquilibriumInput(time[selection], source["grid/r"][:], source["grid/z"][:],
                                equilibrium["psiSep"][selection], fields, cocos, psi_axis, axis_rz)


def load_run_equilibrium(*, imas_entry=None, native_file=None, grid_index=0, cocos=None,
                         start=None, duration_s=None, frame=None):
    """Resolve the run window and load its moving or fixed equilibrium."""
    if imas_entry is not None:
        available = imas_entry.time_range
    elif native_file is not None:
        with h5py.File(native_file, "r") as source:
            time = source["time"]
            available = float(time[0]), float(time[-1])
    else:
        raise ValueError("Choose an IMAS equilibrium occurrence or a native equilibrium file")
    if available is None:
        raise ValueError("The selected equilibrium has no available times")

    start = float(available[0] if start is None else start)
    if available[0] == available[1]:
        frame = 0 if frame is None else frame
        duration_s = 0.01 if duration_s is None else duration_s
    stop = float(available[1] if duration_s is None else start + duration_s)
    if not np.isfinite([start, stop]).all() or stop <= start:
        raise ValueError("Choose a finite run window with a positive duration")
    window = start, stop
    selection = {"window": window} if frame is None else {"frame": frame}
    if imas_entry is not None:
        equilibrium = load_imas_equilibrium(imas_entry.uri, **imas_entry.options, grid_index=grid_index,
                                            cocos=cocos, **selection)
    else:
        equilibrium = load_equilibrium_file(native_file, **selection)
    return equilibrium, window


def initial_control_value(trace, start, *, label):
    """Interpolate a finite control trace at the requested run start."""
    time, values = (np.asarray(column, dtype=float) for column in trace)
    _axis(time, label, 1)
    if time.shape != values.shape or not np.isfinite(values).all():
        raise ValueError(f"{label} needs one finite value per time")
    if not time[0] <= start <= time[-1]:
        raise ValueError(f"{label} must cover the run start. Choose another trace or enter a constant.")
    return float(np.interp(start, time, values))


def _write_equilibrium(path, data):
    with h5py.File(path, "x") as output:
        output["time"] = data.time
        output["grid/r"] = data.r
        output["grid/z"] = data.z
        equilibrium = output.create_group("equilibrium")
        equilibrium["psiSep"] = data.psi_sep
        for name, values in data.fields.items():
            equilibrium[name] = values
        if data.psi_axis is not None and np.isfinite(data.psi_axis).all():
            equilibrium["psi_axis"] = data.psi_axis
        if data.axis_rz is not None and np.isfinite(data.axis_rz).all():
            equilibrium["axis_rz"] = data.axis_rz
        if data.cocos is not None:
            equilibrium["cocos"] = data.cocos


def read_gmsh_nodes(stream):
    """Read node IDs and R–Z coordinates from an open Gmsh 2.2 ASCII mesh."""
    if (stream.readline().strip() != "$MeshFormat"
            or stream.readline().split()[:2] != ["2.2", "0"]):
        raise ValueError("Provide a tagged Gmsh 2.2 ASCII mesh")
    for line in stream:
        if line.strip() == "$Nodes":
            count = int(next(stream))
            nodes = np.loadtxt(stream, usecols=(0, 1, 2), max_rows=count, ndmin=2)
            if count < 1 or nodes.shape != (count, 3) or not np.isfinite(nodes).all():
                raise ValueError("The mesh must contain finite R–Z node coordinates")
            return nodes[:, 0].astype(int), nodes[:, 1:]
    raise ValueError("No nodes found in the Gmsh mesh")


def _check_mesh_support(path, equilibrium):
    with path.open(encoding="ascii") as stream:
        _, points = read_gmsh_nodes(stream)
    lower = [equilibrium.r[0], equilibrium.z[0]]
    upper = [equilibrium.r[-1], equilibrium.z[-1]]
    if np.any(points < lower) or np.any(points > upper):
        raise ValueError("The mesh extends outside equilibrium field support")


@dataclass(frozen=True)
class DensityTarget:
    """Two-way line density and the endpoints of its poloidal chord."""

    time: np.ndarray
    density: np.ndarray
    chord_rz: np.ndarray
    toroidal_angle: float


def load_imas_density_target(uri, time=None, *, channel, occurrence=0, dd_version=None):
    """Read a retracing IMAS chord, optionally resampling to requested physical times."""
    import imas

    if time is not None:
        time = np.asarray(time, dtype=float)
        _axis(time, "Target time")
    with imas.DBEntry(str(uri), "r", dd_version=dd_version) as entry:
        ids = entry.get("interferometer", occurrence, lazy=True, autoconvert=False)
        matches = [item for item in ids.channel if str(item.identifier) == channel]
        if len(matches) != 1:
            raise ValueError(f"Expected one interferometer channel matching {channel!r}")
        sight = matches[0].line_of_sight
        points = np.array([[float(point.r), float(point.z), float(point.phi)] for point in
                           (sight.first_point, sight.second_point, sight.third_point)])
        if (not np.isfinite(points).all() or not np.allclose(points[0], points[2], atol=1e-8, rtol=0)
                or not np.allclose(points[:, 2], points[0, 2], atol=1e-8, rtol=0)
                or np.array_equal(points[0, :2], points[1, :2])):
            raise ValueError("Density feedback requires a straight, retracing chord in one poloidal plane")
        signal = matches[0].n_e_line
        measured_time = np.asarray(signal.time.value if signal.time.has_value else ids.time.value)
        measured = np.asarray(signal.data.value)
        _axis(measured_time, "Interferometer time")
        if measured.shape != measured_time.shape or not np.isfinite(measured).all():
            raise ValueError("Expected one finite line density per diagnostic time")
        if time is None:
            time, target = measured_time.copy(), measured.copy()
        elif time[0] < measured_time[0] or time[-1] > measured_time[-1]:
            raise ValueError("The measured line density must cover the target time range")
        else:
            target = np.interp(time, measured_time, measured)
    if np.any(target <= 0):
        raise ValueError("The density target must be positive")
    inner, outer = points[:2][np.argsort(points[:2, 0], kind="stable")]
    return DensityTarget(time, target, np.stack((inner[:2], outer[:2])), float(inner[2]))


def write_density_target(path, target):
    """Write a two-way line-density target in the solver's HDF5 format."""
    with h5py.File(path, "x") as h5:
        h5["time"] = target.time
        h5["target_density"] = target.density
        for key, value in zip(("x_lower", "y_lower", "x_upper", "y_upper"),
                              target.chord_rz.ravel()):
            h5[key] = value
        h5.attrs["pass_convention"] = "measured two-way"
        h5.attrs["toroidal_angle_rad"] = target.toroidal_angle
    return Path(path)


def write_imas_density_target(path, uri, time, *, channel, occurrence=0, dd_version=None):
    """Write a prescribed two-way line-density target from a retracing IMAS chord."""
    target = load_imas_density_target(uri, time, channel=channel, occurrence=occurrence, dd_version=dd_version)
    return write_density_target(path, target)


def toroidal_integral(values, r, z):
    """Integrate an axisymmetric field on the rectangular (Z, R) grid."""
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return integrate(integrate(values * (2 * np.pi * r), x=r, axis=-1), x=z, axis=-1)


def write_gaussian_heating(path, equilibrium, power_trace, *, rho_center, rho_sigma,
                           absorbed_fraction=1.0, ion_fraction=0.0):
    """Write dimensional Gaussian heating on the axis-connected closed-flux region."""
    from scipy.ndimage import label

    if not (0 <= rho_center < 1 and np.isfinite(rho_sigma) and rho_sigma > 0):
        raise ValueError("Choose a centre in [0, 1) and a positive Gaussian width")
    if not (0 <= absorbed_fraction <= 1 and 0 <= ion_fraction <= 1):
        raise ValueError("Absorbed and ion fractions must be in [0, 1]")
    time, power = map(np.asarray, power_trace)
    _axis(time, "Heating time")
    fixed = equilibrium.time.size == 1
    if (time.shape != power.shape or not np.isfinite(power).all() or np.any(power < 0)
            or (not fixed and (time[0] > equilibrium.time[0] or time[-1] < equilibrium.time[-1]))):
        raise ValueError("Heating power must be finite, nonnegative and cover the equilibrium times")
    psi_axis, axis = equilibrium.psi_axis, equilibrium.axis_rz
    if (psi_axis is None or axis is None or not np.isfinite(psi_axis).all()
            or not np.isfinite(axis).all() or np.any(psi_axis == equilibrium.psi_sep)):
        raise ValueError("Gaussian heating requires the magnetic axis coordinates and flux")
    r, z = equilibrium.r, equilibrium.z
    heat_time = time if fixed else equilibrium.time
    absorbed = absorbed_fraction * np.interp(heat_time, time, power)
    with h5py.File(path, "x") as h5:
        h5["time"], h5["grid/r"], h5["grid/z"] = heat_time, r, z
        power_density = h5.create_group("heating")
        for species in ("ions", "electrons"):
            power_density.create_dataset(species, shape=(heat_time.size, z.size, r.size), dtype=float)
        for i, (axis_r, axis_z) in enumerate(axis):
            flux = equilibrium.fields["psi"][i]
            psi_norm = (flux - psi_axis[i]) / (equilibrium.psi_sep[i] - psi_axis[i])
            components, _ = label(psi_norm < 1)
            core = components[np.argmin(abs(z - axis_z)), np.argmin(abs(r - axis_r))]
            if not core:
                raise ValueError(f"No closed flux around the magnetic axis at {equilibrium.time[i]:g} s")
            rho = np.sqrt(np.maximum(psi_norm, 0))
            weights = np.exp(-0.5 * ((rho - rho_center) / rho_sigma)**2) * (components == core)
            volume = toroidal_integral(weights, r, z)
            if volume <= 0:
                raise ValueError("The equilibrium grid does not resolve the Gaussian")
            shape = weights / volume
            indices = range(heat_time.size) if fixed else (i,)
            for frame in indices:
                heat = shape * absorbed[frame]
                power_density["ions"][frame] = ion_fraction * heat
                power_density["electrons"][frame] = (1 - ion_fraction) * heat
    return Path(path)


def write_control_trace(path, name, trace):
    """Write an HDG control trace on a physical time axis in seconds."""
    time, values = map(np.asarray, trace)
    _axis(time, "Control time")
    if time.shape != values.shape or not np.isfinite(values).all():
        raise ValueError(f"{name} must have one finite value at each time")
    with h5py.File(path, "x") as h5:
        h5["time"], h5[name] = time, values
    return Path(path)


def read_control_trace(path, name):
    """Read the physical times and scalar values of an HDG control trace."""
    with h5py.File(path, "r") as h5:
        return h5["time"][:], h5[name][:]


def read_heating_trace(path):
    """Read the toroidally integrated ion and electron heating in watts."""
    with h5py.File(path, "r") as h5:
        r, z = h5["grid/r"][:], h5["grid/z"][:]
        heat = h5["heating/ions"][:] + h5["heating/electrons"][:]
        return h5["time"][:], toroidal_integral(heat, r, z)


def clip_control_trace(trace, window, *, label="Control trace"):
    """Keep source samples within the run window and interpolate the two endpoints."""
    time, values = (np.asarray(column, dtype=float) for column in trace)
    _axis(time, label)
    if values.shape != time.shape or not np.isfinite(values).all():
        raise ValueError(f"{label} needs one finite value per time")
    start, stop = window
    if not time[0] <= start < stop <= time[-1]:
        raise ValueError(f"{label} does not cover the requested time window")
    interior = (time > start) & (time < stop)
    return (np.r_[start, time[interior], stop],
            np.r_[np.interp(start, time, values), values[interior], np.interp(stop, time, values)])


def prepare_cold_start_inputs(directory, equilibrium, window, *, target=None, puff=0.0, zeff=1.0,
                              heating=None, deposition=None, transport_model=None,
                              impurities=None, impurity_trace=None, geometry=None):
    """Write native inputs and return their paths and scalar preview traces.

    Pass a DensityTarget or native file for the density target. Puff and Zeff
    accept constants, (time, value) schedules, or native files. Heating accepts
    a power schedule for Gaussian deposition or a precomputed native file.
    Impurities map species to concentration fractions in solver order.
    """
    import f90nml

    directory = Path(directory)
    paths, traces = {}, {}
    if geometry is not None:
        paths["geometry_path"] = Path(geometry)
    if isinstance(target, DensityTarget):
        time, density = clip_control_trace((target.time, target.density), window, label="Density target")
        target = write_density_target(directory / "target_density.h5",
                                      replace(target, time=time, density=density))
    if target is not None:
        time, density = clip_control_trace(read_control_trace(target, "target_density"), window,
                                          label="Density target")
        paths["target_density_path"] = Path(target)
        traces["Line density"] = time, density / 2
    for key, source, label in (("puff", puff, "Puff"), ("zeff", zeff, "Effective charge")):
        if isinstance(source, (str, Path)):
            path = Path(source)
            trace = clip_control_trace(read_control_trace(path, key), window, label=label)
        elif np.isscalar(source):
            if not np.isfinite(source):
                raise ValueError(f"{label} must be finite")
            traces[label] = window, [float(source)] * 2
            continue
        else:
            trace = clip_control_trace(source, window, label=label)
            path = write_control_trace(directory / f"{key}.h5", key, trace)
        paths[f"{key}_path"] = path
        traces[label] = trace
    if heating is not None:
        if not isinstance(heating, (str, Path)):
            heat_window = equilibrium.time[[0, -1]] if len(equilibrium.time) > 1 else window
            power = clip_control_trace(heating, heat_window, label="Auxiliary heating")
            heating = write_gaussian_heating(directory / "heating.h5", equilibrium, power, **(deposition or {}))
        traces["Heating"] = clip_control_trace(read_heating_trace(heating), window, label="Auxiliary heating")
        paths["external_heating_path"] = Path(heating)
    if transport_model is not None:
        path = directory / "transport_model.nml"
        if isinstance(transport_model, (str, Path)):
            _copy_transport_model(Path(transport_model), directory)
        else:
            model = deepcopy(transport_model)
            _stage_transport_profile(model, Path.cwd(), directory)
            model.write(path)
        paths["transport_model_path"] = path
    if impurity_trace is not None and not impurities:
        raise ValueError("Configure an impurity species before supplying its concentration trace")
    if impurities:
        if any(name not in ("N", "W") or not 0 <= fraction <= 1 for name, fraction in impurities.items()):
            raise ValueError("Supply supported impurity species (N or W) and fractions in [0, 1]")
        model = dict(n_impurities=len(impurities), impurity_names=list(impurities),
                     impurity_concentrations=list(impurities.values()))
        if impurity_trace is not None:
            model["impurity_concentration_path"] = "impurity_concentration.h5"
            paths["impurity_concentration_path"] = Path(impurity_trace)
            traces["First impurity fraction"] = clip_control_trace(
                read_control_trace(impurity_trace, "impurity_concentration"), window,
                label="First impurity fraction",
            )
        path = directory / "impurity_model.nml"
        f90nml.Namelist({"impurity_radiation_lst": model}).write(path)
        paths["impurity_model_path"] = path
    return paths, traces


def configure_cold_start_deck(param_template, input_files, traces, *, settings=None, overrides=None):
    """Apply selected inputs and namelist settings to a cold-start template.

    The input files and traces come from prepare_cold_start_inputs(). The caller
    chooses the physical and numerical settings by namelist group. Explicit
    overrides are applied last. stage_transient_run() writes the resulting deck.
    """
    import f90nml

    deck = deepcopy(param_template) if isinstance(param_template, f90nml.Namelist) else f90nml.read(param_template)
    for group, values in (settings or {}).items():
        deck[group].update(values)
    legacy_profile = input_files.get("diffusion_1d_path")
    if _legacy_diffusion_requested(deck, legacy_profile) and deck["switch_lst"].get("transport_1d"):
        raise ValueError(_COMBINED_DIFFUSION_ERROR)
    deck["phys_lst"].update(puff=float(traces["Puff"][1][0]),
                            zeff=float(traces["Effective charge"][1][0]))
    deck["switch_lst"].update(
        target_variable=int("target_density_path" in input_files),
        transport_1d="transport_model_path" in input_files,
        external_heating="external_heating_path" in input_files,
        impurity_radiation="impurity_model_path" in input_files,
    )
    inputs = deck["input_lst"]
    inputs.update(puff_path="", zeff_path="")
    deck["utils_lst"]["line_integrated_density_diagnostics"] = (
        "target_density_path" in input_files or bool(inputs.get("density_chord"))
    )
    for group, values in (overrides or {}).items():
        deck[group].update(values)
    _remove_retired_parameters(deck)
    if _legacy_diffusion_requested(deck, legacy_profile):
        if deck["switch_lst"].get("transport_1d") or "transport_model_path" in input_files:
            raise ValueError(_COMBINED_DIFFUSION_ERROR)
        # Preserve the input path when returning an in-memory deck for staging.
        if not isinstance(param_template, f90nml.Namelist) and inputs.get("diffusion_1d_path"):
            profile_path = Path(inputs["diffusion_1d_path"]).expanduser()
            inputs["diffusion_1d_path"] = str((Path(param_template).parent / profile_path).resolve())
    else:
        deck["switch_lst"].pop("import_diffusion_1d", None)
        inputs.pop("diffusion_1d_path", None)
    return deck


def _remove_retired_parameters(deck):
    """Use current solver inputs when generating a deck from a historical template."""
    retired = {
        "phys_lst": ("density_source", "ener_source_e", "ener_source_ee", "sigma_source",
                     "fluxg_trunc", "part_source", "ener_source", "pohmic", "puff_slope"),
        "numer_lst": ("bohmtypebc",),
        "input_lst": ("divide_by_2pi", "jtor_dimensions", "puff_dimension",
                      "target_density_dimension", "target_density_xpr_dimension", "zeff_dimension"),
    }
    for group, keys in retired.items():
        for key in keys:
            deck.get(group, {}).pop(key, None)
    deck.setdefault("phys_lst", {})
    deck["phys_lst"].setdefault("epn", 2.5)


_TRANSIENT_INPUTS = {
    "geometry_path": ("adapt_lst", "geometry.geo"),
    "target_density_path": ("input_lst", "target_density.h5"),
    "target_density_xpr_path": ("input_lst", "target_density_xpr.h5"),
    "puff_path": ("input_lst", "puff.h5"),
    "zeff_path": ("input_lst", "zeff.h5"),
    "external_heating_path": ("input_lst", "heating.h5"),
    "transport_model_path": ("input_lst", "transport_model.nml"),
    "impurity_model_path": ("input_lst", "impurity_model.nml"),
    "impurity_concentration_path": (None, "impurity_concentration.h5"),
}


_COMBINED_DIFFUSION_ERROR = (
    "Legacy diffusion import combined with a transport model requires separate review. "
    "The old import was added before the calculated transport model."
)


def _legacy_diffusion_requested(deck, explicit_profile=None):
    return bool(deck["switch_lst"].get("import_diffusion_1d") or explicit_profile is not None)


def _migrate_legacy_diffusion(deck, source_directory, *, explicit_profile=None, transport_supplied=False):
    """Convert a legacy additive diffusion import to a prescribed transport model."""
    import f90nml

    switches, inputs = deck["switch_lst"], deck["input_lst"]
    active = _legacy_diffusion_requested(deck, explicit_profile)
    legacy_path = inputs.pop("diffusion_1d_path", None)
    switches.pop("import_diffusion_1d", None)
    if not active:
        return None
    if switches.get("transport_1d") or transport_supplied:
        raise ValueError(_COMBINED_DIFFUSION_ERROR)
    if explicit_profile is not None:
        profile = Path(explicit_profile).expanduser().resolve()
    elif legacy_path:
        profile = (Path(source_directory) / Path(legacy_path).expanduser()).resolve()
    else:
        raise ValueError("An active legacy diffusion import requires its HDF5 profile file")
    if not profile.is_file():
        raise FileNotFoundError(profile)
    switches["transport_1d"] = True
    inputs["transport_model_path"] = "transport_model.nml"
    return f90nml.Namelist({"transport_model_1d_lst": {
        "transport_model": "prescribed",
        "profile_path": str(profile),
        "profile_operation": "add",
        "transport_region_policy": "legacy_all_regions",
    }})


def stage_transient_run(directory, equilibrium, *, mesh, param_template, input_files,
                        window=None, reference_nodes=None):
    """Stage a 2D physical-time cold start using the supplied solver settings.

    Supply a tagged Gmsh mesh or a .geo for native solver meshing. Pass a
    template path or an edited f90nml.Namelist. Map active auxiliary
    namelist path keys to local files in input_files. A window in seconds
    can restrict the run without changing its input schedules.
    """
    import f90nml

    if isinstance(param_template, f90nml.Namelist):
        deck = deepcopy(param_template)
        source_directory = Path.cwd()
    else:
        deck = f90nml.read(param_template)
        source_directory = Path(param_template).parent
    _remove_retired_parameters(deck)
    time = deck["time_lst"]
    mode = time.get("time_mode", "").lower()
    if mode not in ("fixed", "adaptive", "prescribed") or time.get("time_units") != "seconds":
        raise ValueError("Use a physical-time template with time_units = 'seconds'")
    if window is not None:
        time["t_start"], time["t_final"] = map(float, window)
    start, stop = float(time.get("t_start", 0.0)), float(time["t_final"])
    if not np.isfinite([start, stop]).all() or start >= stop:
        raise ValueError("Use a finite run window with start < stop")
    if equilibrium.time.size > 1 and not equilibrium.time[0] <= start < stop <= equilibrium.time[-1]:
        raise ValueError("The moving equilibrium does not cover the run time window")
    if mode == "prescribed" and equilibrium.time.size < 2:
        raise ValueError("Prescribed timesteps require a moving equilibrium")

    switches, inputs = deck["switch_lst"], deck["input_lst"]
    input_files = dict(input_files)
    migrated_model = _migrate_legacy_diffusion(
        deck, source_directory, explicit_profile=input_files.pop("diffusion_1d_path", None),
        transport_supplied="transport_model_path" in input_files,
    )
    if migrated_model is not None:
        input_files["transport_model_path"] = migrated_model
    if switches.get("steady") or switches.get("psdtime") or time.get("tis", 1) != 1:
        raise ValueError("Use a transient BDF1 template")
    if switches.get("readmeshfromsol") or not switches.get("read_gmsh"):
        raise ValueError("The cold-start template must read a Gmsh mesh")
    switches["me"] = equilibrium.time.size > 1
    inputs.update(field_path="equilibrium.h5", field_from_grid=True, jtor_path="", save_folder="outputs/")
    unexpected = input_files.keys() - _TRANSIENT_INPUTS.keys()
    if unexpected:
        raise ValueError(f"Unrecognized solver input keys: {', '.join(sorted(unexpected))}")
    required = set()
    target_mode = switches.get("target_variable", 0)
    if target_mode in (1, 2, 3):
        required.add("target_density_path")
    if (deck.get("utils_lst", {}).get("line_integrated_density_diagnostics")
            and not inputs.get("density_chord") and "target_density_path" in input_files):
        with h5py.File(input_files["target_density_path"], "r") as target:
            inputs["density_chord"] = [
                float(np.asarray(target[key][()]).item())
                for key in ("x_lower", "y_lower", "x_upper", "y_upper")
            ]
    for switch, key in (("external_heating", "external_heating_path"), ("transport_1d", "transport_model_path"),
                        ("impurity_radiation", "impurity_model_path")):
        if switches.get(switch):
            required.add(key)
    if target_mode == 3 and switches.get("impurity_radiation"):
        required.add("target_density_xpr_path")
    mesh = Path(mesh)
    if mesh.suffix == ".geo":
        supplied = input_files.get("geometry_path")
        if supplied is not None and Path(supplied).resolve() != mesh.resolve():
            raise ValueError("Use the startup geometry for adaptation when starting from .geo")
        input_files = {**input_files, "geometry_path": mesh}
    if deck["adapt_lst"].get("adaptivity") or deck["adapt_lst"].get("repair_initial_mesh"):
        required.add("geometry_path")
    for key in ("zeff_path", "puff_path"):
        if inputs.get(key):
            required.add(key)
    missing = required - input_files.keys()
    if missing:
        raise ValueError(f"Supply a file for each active input: {', '.join(sorted(missing))}")
    assets = {}
    for key, (group, filename) in _TRANSIENT_INPUTS.items():
        if key in input_files:
            assets[filename] = (migrated_model if key == "transport_model_path" and migrated_model is not None
                                else Path(input_files[key]))
        if group is not None:
            deck[group][key] = filename if key in input_files else ""
    return _stage_run(directory, equilibrium, mesh, deck, reference_nodes, assets)


def stage_ohmic_run(directory, equilibrium, *, mesh, param_template,
                    start, stop, dt, puff, zeff=1.0, compute_from_flux=True,
                    reference_nodes=None):
    """Stage an axisymmetric 2D Ohmic transient in a new run directory.

    The user-supplied template sets the initial plasma, transport coefficients,
    mesh boundary conditions, and linear solver. Times are in seconds and puff
    is in particles/s. The run uses constant puff and Zeff. Pass reference_nodes
    for an older solver or to override the embedded triangular Fekete nodes.
    """
    import f90nml

    if not np.isfinite([start, stop, dt, puff, zeff]).all() or not (start < stop and dt > 0):
        raise ValueError("Settings must be finite with start < stop and dt > 0")
    if puff < 0 or zeff < 1:
        raise ValueError("Puff must be nonnegative and Zeff must be at least one")
    time = equilibrium.time
    if time.size > 1 and not time[0] <= start < stop <= time[-1]:
        raise ValueError("The moving equilibrium does not cover the run time window")
    references = {"Br", "Bz", "Jtor"}
    if not references <= equilibrium.fields.keys():
        if not compute_from_flux:
            raise ValueError("Using stored fields for Ohmic heating requires Br, Bz and Jtor")
        if equilibrium.cocos is None:
            raise ValueError("Flux-derived Ohmic heating needs COCOS when Br, Bz or Jtor are absent")
    deck = f90nml.read(param_template)
    migrated_model = _migrate_legacy_diffusion(deck, Path(param_template).parent)
    updates = {
        "switch_lst": dict(steady=False, psdtime=False, axisym=True, read_gmsh=True,
                           readmeshfromsol=False, testcase=54, ohmicsrc=True, gmsh2h5=False,
                           savenr=False, savenr_debug=False, me=time.size > 1,
                           target_variable=0, external_heating=False, impurity_radiation=False,
                           transport_1d=migrated_model is not None, rmp=False, ripple=False,
                           diff_reverse_ip=False),
        "input_lst": dict(field_path="equilibrium.h5", field_from_grid=True,
                          compute_from_flux=compute_from_flux, jtor_path="", save_folder="outputs/",
                          puff_path="", zeff_path="", target_density_path="", target_density_xpr_path="",
                          transport_model_path="transport_model.nml" if migrated_model is not None else "",
                          impurity_model_path="", external_heating_path=""),
        "adapt_lst": dict(adaptivity=False, repair_initial_mesh=False, time_adapt=False,
                          nr_adapt=False, div_adapt=False, rest_adapt=False, osc_adapt=False,
                          geometry_path=""),
        "time_lst": dict(time_mode="fixed", time_units="seconds", t_start=float(start),
                         t_final=float(stop), dt0=float(dt), tis=1, dt_reduce_on_failure=False,
                         dt_min=0.0, dt_max=0.0, dt_grow_on_easy=False, newton_predictor=False),
        "phys_lst": dict(puff=float(puff), zeff=float(zeff), heating_power=0.0),
    }
    if not compute_from_flux:
        updates["input_lst"]["field_direction_from_element_flux"] = False
    for group, values in updates.items():
        if group not in deck:
            raise ValueError(f"The solver parameter template must contain &{group.upper()}")
        deck[group].update(values)
    _remove_retired_parameters(deck)
    assets = {"transport_model.nml": migrated_model} if migrated_model is not None else {}
    return _stage_run(directory, equilibrium, Path(mesh), deck, reference_nodes, assets)


def _stage_run(directory, equilibrium, mesh, deck, reference_nodes, assets):
    geometry_startup = mesh.suffix == ".geo" and assets.get("geometry.geo") == mesh
    if not geometry_startup:
        _check_mesh_support(mesh, equilibrium)
    if reference_nodes is not None:
        assets = {**assets, "positionFeketeNodesTri2D.h5": Path(reference_nodes)}
    for path in assets.values():
        if isinstance(path, Path) and not path.is_file():
            raise FileNotFoundError(path)
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / directory.name
        staging.mkdir()
        (staging / "outputs").mkdir()
        (staging / "res").mkdir()
        if not geometry_startup:
            copyfile(mesh, staging / "mesh.msh")
        for filename, path in assets.items():
            if filename == "transport_model.nml":
                _copy_transport_model(path, staging)
            else:
                copyfile(path, staging / filename)
        _write_equilibrium(staging / "equilibrium.h5", equilibrium)
        deck.write(staging / "param.txt")
        staging.rename(directory)
    return directory


def _stage_transport_profile(model, source_directory, destination):
    settings = model.get("transport_model_1d_lst", {})
    if settings.get("transport_model") != "prescribed":
        return False
    profile = settings.get("profile_path")
    if not profile:
        raise ValueError("Prescribed transport requires profile_path")
    source = source_directory / Path(profile).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    target = destination / "transport_profiles.h5"
    if source.resolve() != target.resolve():
        copyfile(source, target)
    settings["profile_path"] = target.name
    return True


def _copy_transport_model(source, destination, *, profile_directory=None):
    import f90nml

    if isinstance(source, f90nml.Namelist):
        model = deepcopy(source)
        source_directory = profile_directory or Path.cwd()
    else:
        model = f90nml.read(source)
        source_directory = profile_directory or source.parent
    if _stage_transport_profile(model, source_directory, destination) or isinstance(source, f90nml.Namelist):
        model.write(destination / "transport_model.nml")
    else:
        copyfile(source, destination / "transport_model.nml")


def write_run_launcher(directory, executable, *, mpi_ranks=1, omp_threads=1,
                       launcher="mpirun", mpi_options=(), environment=None, restart=None,
                       mesh_name=None, script_name="run.sh", append_log=False, replace=False):
    """Write a standalone Bash launcher for a staged run and return its path."""
    directory = Path(directory).resolve()
    for label, count in (("MPI ranks", mpi_ranks), ("OpenMP threads", omp_threads)):
        if not isinstance(count, int) or type(count) is bool or count < 1:
            raise ValueError(f"{label} must be a positive integer")
    if "-serial-" in Path(executable).name and mpi_ranks != 1:
        raise ValueError("A serial HDG executable must use one MPI rank")
    command = [str(launcher), "-n", str(mpi_ranks), *map(str, mpi_options),
               str(Path(executable).expanduser().resolve())]
    lines = ["#!/usr/bin/env bash", "set -eo pipefail", 'cd -- "$(dirname -- "$0")"']
    if environment is not None:
        lines.append(f"source {shlex.quote(str(Path(environment).expanduser().resolve()))}")
    solution_arg = ""
    if restart is not None:
        restart = Path(restart).resolve()
        if not restart.is_file():
            raise FileNotFoundError(restart)
        name = restart.name if restart.parent == directory else str(restart)
        solution_arg = " " + shlex.quote(name)
    if mesh_name is None:
        mesh_name = "mesh.msh"
        if not (directory / mesh_name).is_file() and (directory / "geometry.geo").is_file():
            mesh_name = "geometry.geo"
    mesh_arg = '"$PWD/mesh.msh"' if mesh_name == "mesh.msh" else '"$PWD/"' + shlex.quote(mesh_name)
    lines += [
        f"export OMP_NUM_THREADS={omp_threads} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        f"{shlex.join(command)} {mesh_arg}{solution_arg} 2>&1"
        f' | tee {"-a " if append_log else ""}run.log',
    ]
    path = directory / script_name
    if replace:
        with TemporaryDirectory(dir=directory) as temporary:
            pending = Path(temporary) / path.name
            pending.write_text("\n".join(lines) + "\n", encoding="utf-8")
            pending.chmod(0o755)
            pending.replace(path)
        return path
    with path.open("x", encoding="utf-8") as script:
        script.write("\n".join(lines) + "\n")
    path.chmod(0o755)
    return path
