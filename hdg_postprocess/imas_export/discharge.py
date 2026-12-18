import gc
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .common import extend_time_metadata
from .config import IMASExportMetadata, RectangularGrid2D, SolutionSnapshotSource
from .equilibrium import build_equilibrium_metadata, populate_equilibrium_timeslice, sample_equilibrium_fields
from .ggd_geometry import populate_grid_reference_ggd_entry, populate_rectangular_grid_ggd_entry
from .plasma_profiles import build_plasma_profiles_metadata, populate_plasma_ggd, sample_plasma_fields
from .summary import build_summary_export_metadata, populate_summary_ids


def write_discharge(
    entry,
    solutions,
    metadata: IMASExportMetadata,
    grid,
    *,
    include_summary=True,
    include_equilibrium=True,
    include_plasma_profiles=True,
    sort_by_time=False,
    time_getter=None,
    sample_workers=None,
):
    if not solutions:
        raise ValueError("Full-discharge export requires at least one solution snapshot.")
    if time_getter is None:
        raise ValueError("A time_getter callable must be provided for full-discharge export.")

    grids = build_discharge_grids(len(solutions), grid)
    timed_snapshots, controls = build_timed_snapshots(
        solutions,
        grids,
        sort_by_time=sort_by_time,
        time_getter=time_getter,
    )
    times = [time_value for time_value, _, _ in timed_snapshots]
    sampled_snapshots = build_sampled_discharge_snapshots(
        timed_snapshots,
        include_plasma_profiles=include_plasma_profiles,
        include_equilibrium=include_equilibrium,
        sample_workers=sample_workers,
    )

    written = {}
    if include_summary:
        summary = build_discharge_summary_ids(timed_snapshots, metadata, times, puff_rates=controls[:, 0])
        entry.put(summary, metadata.occurrence)
        written["summary"] = build_written_ids_info(metadata, times)
        release_large_object(summary)

    plasma_grid_reference_paths = None
    equilibrium_grid_reference_paths = None
    if include_plasma_profiles:
        plasma_grid_reference_paths = build_discharge_grid_reference_paths(metadata.occurrence, timed_snapshots)
    if include_equilibrium and include_plasma_profiles:
        equilibrium_grid_reference_paths = build_equilibrium_grid_reference_paths(
            metadata.occurrence,
            timed_snapshots,
        )

    if include_plasma_profiles:
        plasma = build_discharge_plasma_profiles_ids(
            timed_snapshots,
            metadata,
            grid_reference_paths=plasma_grid_reference_paths,
            sampled_snapshots=sampled_snapshots,
            zeff_values=controls[:, 1],
        )
        entry.put(plasma, metadata.occurrence)
        written["plasma_profiles"] = build_written_ids_info(metadata, times)
        release_large_object(plasma)

    if include_equilibrium:
        equilibrium = build_discharge_equilibrium_ids(
            timed_snapshots,
            metadata,
            grid_reference_paths=equilibrium_grid_reference_paths,
            sampled_snapshots=sampled_snapshots,
        )
        entry.put(equilibrium, metadata.occurrence)
        written["equilibrium"] = build_written_ids_info(metadata, times)
        release_large_object(equilibrium)

    return written


def build_discharge_summary_ids(timed_snapshots, metadata, times, *, puff_rates=None):
    import imas

    _, first_snapshot, _ = timed_snapshots[0]
    first_solution, owned = load_snapshot(first_snapshot)

    summary = imas.IDSFactory().summary()

    try:
        extracted = build_summary_export_metadata(first_solution, metadata, times=times)
        populate_summary_ids(
            summary,
            metadata,
            extracted,
            time_values=times,
            workflow="time_dependent_discharge",
            description_prefix="Exported full discharge from SOLEDGE-HDG by hdg_postprocess.",
        )
        if puff_rates is None:
            puff_rates = _read_discharge_controls(timed_snapshots)[:, 0]
        if np.isfinite(puff_rates).any():
            summary.gas_injection_rates.total.value = puff_rates
            summary.gas_injection_rates.total.source = "SOLEDGE-HDG physics/puff"
    finally:
        release_snapshot(first_solution, owned)

    return summary


def build_discharge_plasma_profiles_ids(
    timed_snapshots,
    metadata: IMASExportMetadata,
    *,
    grid_reference_paths=None,
    sampled_snapshots=None,
    zeff_values=None,
):
    import imas

    first_time, first_snapshot, first_grid = timed_snapshots[0]
    first_solution, owned = load_snapshot(first_snapshot)
    times = np.asarray([time_value for time_value, _, _ in timed_snapshots], dtype=float)

    plasma = imas.IDSFactory().plasma_profiles()
    plasma.ids_properties.homogeneous_time = imas.ids_defs.IDS_TIME_MODE_HOMOGENEOUS
    plasma.time = times

    plasma.grid_ggd.resize(len(timed_snapshots))
    if grid_reference_paths is None:
        grid_reference_paths = build_discharge_grid_reference_paths(metadata.occurrence, timed_snapshots)
    for grid_index, (time_value, _, grid) in enumerate(timed_snapshots, start=1):
        reference_path = grid_reference_paths[grid_index - 1]
        if reference_path is None:
            populate_rectangular_grid_ggd_entry(
                plasma.grid_ggd[grid_index - 1],
                grid,
                float(time_value),
                grid_name="rectangular_rz",
                grid_index=grid_index,
            )
        else:
            populate_grid_reference_ggd_entry(
                plasma.grid_ggd[grid_index - 1],
                time_value=float(time_value),
                path=reference_path,
                grid_name="rectangular_rz",
                grid_index=grid_index,
            )

    plasma.ggd.resize(len(timed_snapshots))
    for index, (time_value, snapshot, grid) in enumerate(timed_snapshots):
        if sampled_snapshots is None:
            solution, snapshot_owned = load_snapshot(snapshot)
            try:
                sampled = sample_plasma_fields(solution, grid)
            finally:
                release_snapshot(solution, snapshot_owned)
        else:
            sampled = sampled_snapshots[index]["plasma"]
        plasma.ggd[index].time = float(time_value)
        populate_plasma_ggd(plasma.ggd[index], sampled, grid_index=index + 1)

    try:
        if zeff_values is None:
            zeff_values = _read_discharge_controls(timed_snapshots)[:, 1]
        if np.isfinite(zeff_values).any():
            plasma.global_quantities.z_eff_resistive = zeff_values

        plasma.code.name = "SOLEDGE-HDG"
        plasma.code.repository = "hdg_postprocess"
        plasma.code.description = "Time-resolved plasma profiles exported from SOLEDGE-HDG by hdg_postprocess."
        plasma.code.parameters = json.dumps(
            build_discharge_plasma_profiles_metadata(
                first_solution,
                first_grid,
                times,
                grid_reference_paths=grid_reference_paths,
            ),
            sort_keys=True,
        )
    finally:
        release_snapshot(first_solution, owned)

    return plasma


def build_discharge_equilibrium_ids(
    timed_snapshots,
    metadata: IMASExportMetadata,
    *,
    grid_reference_paths=None,
    sampled_snapshots=None,
):
    import imas

    first_time, first_snapshot, first_grid = timed_snapshots[0]
    first_solution, owned = load_snapshot(first_snapshot)
    times = np.asarray([time_value for time_value, _, _ in timed_snapshots], dtype=float)

    eq = imas.IDSFactory().equilibrium()
    eq.ids_properties.homogeneous_time = imas.ids_defs.IDS_TIME_MODE_HOMOGENEOUS
    eq.time = times

    eq.grids_ggd.resize(len(timed_snapshots))
    for grid_index, (time_value, _, grid) in enumerate(timed_snapshots, start=1):
        populate_discharge_equilibrium_grid(
            eq.grids_ggd[grid_index - 1],
            grid,
            time_value=time_value,
            grid_index=grid_index,
            grid_reference_path=None if grid_reference_paths is None else grid_reference_paths[grid_index - 1],
        )

    eq.time_slice.resize(len(timed_snapshots))
    for index, (time_value, snapshot, grid) in enumerate(timed_snapshots):
        if sampled_snapshots is None:
            solution, snapshot_owned = load_snapshot(snapshot)
            try:
                sampled_fields = sample_equilibrium_fields(solution, grid)
            finally:
                release_snapshot(solution, snapshot_owned)
        else:
            sampled_fields = sampled_snapshots[index]["equilibrium"]
        eq.time_slice[index].time = float(time_value)
        populate_equilibrium_timeslice(eq.time_slice[index], sampled_fields, grid_index=index + 1)

    try:
        eq.code.name = "SOLEDGE-HDG"
        eq.code.repository = "hdg_postprocess"
        eq.code.description = "Time-resolved equilibrium exported from SOLEDGE-HDG by hdg_postprocess."

        eq_metadata = build_equilibrium_metadata(first_solution, metadata, first_grid)
        eq_metadata["snapshot_count"] = len(timed_snapshots)
        eq_metadata["exported_times_s"] = times.tolist()
        explicit_grid_count = count_explicit_grids(grid_reference_paths, len(timed_snapshots))
        eq_metadata["grid_count"] = explicit_grid_count
        eq_metadata["grid_reference_count"] = len(timed_snapshots) - explicit_grid_count
        eq_metadata["time_varying_grid"] = explicit_grid_count > 1
        eq_metadata["representation_note"] = (
            "Exported as a time-resolved discharge on rectangular cylindrical (R,Z) GGD meshes "
            "through equilibrium.grids_ggd[i]/time_slice[i].ggd."
        )
        if grid_reference_paths is not None:
            eq_metadata["ggd_grid_reference_note"] = (
                "equilibrium.grids_ggd[i] references the topology stored in plasma_profiles.grid_ggd[i] "
                "to avoid duplicate rectangular GGD geometry."
            )
        eq.code.parameters = json.dumps(eq_metadata, sort_keys=True)
    finally:
        release_snapshot(first_solution, owned)

    return eq


def build_discharge_grids(snapshot_count, grid):
    if isinstance(grid, RectangularGrid2D):
        return [grid] * snapshot_count

    grids = list(grid)
    if len(grids) != snapshot_count:
        raise ValueError(
            "When exporting a full discharge with time-varying grids, the grid sequence "
            "must have the same length as the solution sequence."
        )
    for index, one_grid in enumerate(grids):
        if not isinstance(one_grid, RectangularGrid2D):
            raise TypeError(
                f"Grid {index} is not a RectangularGrid2D instance. "
                "The full-discharge exporter currently supports rectangular (R,Z) GGD grids."
            )
    return grids


def build_timed_snapshots(snapshots, grids, *, sort_by_time, time_getter):
    timed_snapshots = []
    previous_time = None

    for index, (snapshot, grid) in enumerate(zip(snapshots, grids)):
        solution, owned = load_snapshot(snapshot)
        try:
            time_value = time_getter(solution)
            if time_value is None:
                raise ValueError(
                    "Full-discharge export requires physically meaningful times for every snapshot. "
                    f"Snapshot {index} does not provide one."
                )
            time_value = float(time_value)
            if not sort_by_time and previous_time is not None and time_value < previous_time:
                raise ValueError(
                    "Full-discharge export expects snapshots to already be ordered in time. "
                    f"Snapshot {index} has time {time_value} s after {previous_time} s."
                )
            timed_snapshots.append((time_value, snapshot, grid, _snapshot_controls(solution)))
            previous_time = time_value
        finally:
            release_snapshot(solution, owned)

    if sort_by_time:
        timed_snapshots.sort(key=lambda item: item[0])
    return [item[:3] for item in timed_snapshots], np.asarray([item[3] for item in timed_snapshots])


def _snapshot_controls(solution):
    physics = solution.parameters.get("physics", {})
    return [float(np.asarray(physics[name]).item()) if name in physics else np.nan
            for name in ("puff", "Zeff")]


def _read_discharge_controls(timed_snapshots):
    controls = []
    for _, snapshot, _ in timed_snapshots:
        solution, owned = load_snapshot(snapshot)
        try:
            controls.append(_snapshot_controls(solution))
        finally:
            release_snapshot(solution, owned)
    return np.asarray(controls)


def populate_discharge_equilibrium_grid(
    grids_ggd_entry,
    grid,
    *,
    time_value,
    grid_index,
    grid_reference_path,
):
    if grid_reference_path is None:
        populate_rectangular_grid_ggd_entry(
            grids_ggd_entry,
            grid,
            float(time_value),
            grid_name="rectangular_rz",
            grid_index=grid_index,
        )
        return

    populate_grid_reference_ggd_entry(
        grids_ggd_entry,
        time_value=float(time_value),
        path=str(grid_reference_path),
        grid_name="rectangular_rz",
        grid_index=grid_index,
    )


def build_discharge_grid_reference_paths(occurrence, timed_snapshots):
    reference_paths = []
    first_seen = {}
    for grid_index, (_, _, grid) in enumerate(timed_snapshots, start=1):
        signature = grid_signature(grid)
        if signature not in first_seen:
            first_seen[signature] = grid_index
            reference_paths.append(None)
        else:
            source_index = first_seen[signature]
            reference_paths.append(
                f"#plasma_profiles:{int(occurrence)}/grid_ggd({int(source_index)})"
            )
    return reference_paths


def build_equilibrium_grid_reference_paths(occurrence, timed_snapshots):
    reference_paths = []
    first_seen = {}
    for grid_index, (_, _, grid) in enumerate(timed_snapshots, start=1):
        signature = grid_signature(grid)
        if signature not in first_seen:
            first_seen[signature] = grid_index
        source_index = first_seen[signature]
        reference_paths.append(
            f"#plasma_profiles:{int(occurrence)}/grid_ggd({int(source_index)})"
        )
    return reference_paths


def build_written_ids_info(metadata, times):
    return {"occurrence": int(metadata.occurrence), "time_count": len(times)}


def build_sampled_discharge_snapshots(
    timed_snapshots,
    *,
    include_plasma_profiles,
    include_equilibrium,
    sample_workers=None,
):
    if not include_plasma_profiles and not include_equilibrium:
        return None
    if sample_workers is None:
        sample_workers = 1
    sample_workers = int(sample_workers)
    if sample_workers < 1:
        raise ValueError("sample_workers must be >= 1.")

    payload = [
        (snapshot, grid, include_plasma_profiles, include_equilibrium)
        for _, snapshot, grid in timed_snapshots
    ]
    if sample_workers == 1 or not all(isinstance(snapshot, SolutionSnapshotSource) for _, snapshot, _ in timed_snapshots):
        return [sample_discharge_snapshot_fields(item) for item in payload]

    with ProcessPoolExecutor(max_workers=sample_workers) as executor:
        return list(executor.map(sample_discharge_snapshot_fields, payload))


def sample_discharge_snapshot_fields(payload):
    snapshot, grid, include_plasma_profiles, include_equilibrium = payload
    solution, owned = load_snapshot(snapshot)
    try:
        sampled = {}
        if include_plasma_profiles:
            sampled["plasma"] = sample_plasma_fields(solution, grid)
        if include_equilibrium:
            sampled["equilibrium"] = sample_equilibrium_fields(solution, grid)
        return sampled
    finally:
        release_snapshot(solution, owned)


def load_snapshot(snapshot):
    if isinstance(snapshot, SolutionSnapshotSource):
        return snapshot.load(), True
    return snapshot, False


def release_snapshot(snapshot, owned):
    if owned:
        del snapshot
        gc.collect()


def release_large_object(value):
    del value
    gc.collect()


def build_discharge_plasma_profiles_metadata(solution, grid, times, *, grid_reference_paths=None):
    metadata_dict = build_plasma_profiles_metadata(solution, grid)
    extend_time_metadata(metadata_dict, times)
    explicit_grid_count = count_explicit_grids(grid_reference_paths, len(times))
    metadata_dict["grid_count"] = explicit_grid_count
    metadata_dict["grid_reference_count"] = len(times) - explicit_grid_count
    metadata_dict["time_varying_grid"] = explicit_grid_count > 1
    if grid_reference_paths is not None and any(path is not None for path in grid_reference_paths):
        metadata_dict["ggd_grid_reference_note"] = (
            "When consecutive snapshots reuse the same rectangular grid, plasma_profiles.grid_ggd[i] "
            "may reference the first explicit topology entry through the IMAS path field instead of "
            "repeating the full grid description."
        )
    return metadata_dict


def grid_signature(grid):
    return (
        float(grid.r_min),
        float(grid.r_max),
        int(grid.nr),
        float(grid.z_min),
        float(grid.z_max),
        int(grid.nz),
    )


def count_explicit_grids(grid_reference_paths, snapshot_count):
    if grid_reference_paths is None:
        return int(snapshot_count)
    return sum(path is None for path in grid_reference_paths)
