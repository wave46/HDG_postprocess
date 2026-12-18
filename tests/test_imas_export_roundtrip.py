import json

import numpy as np
import pytest

imas = pytest.importorskip("imas")

from hdg_postprocess.api import load_reference_element, load_solution
from hdg_postprocess.imas_export import (
    IMASExportMetadata,
    RectangularGrid2D,
    append_solution_snapshot,
    build_summary_ids,
    equilibrium_slice,
    load_ids,
    plasma_slice,
    solution_time_seconds,
    write_discharge_imas_netcdf,
    write_imas_netcdf,
)
from hdg_postprocess.imas_export.equilibrium import sample_equilibrium_fields
from hdg_postprocess.imas_export.plasma_profiles import sample_plasma_fields

from helpers import require_scenario_data, scenario_map


def _load_solution_from_scenario(cfg):
    solution = load_solution(
        cfg["solution_path"],
        cfg["solution_base"],
        cfg.get("mesh_path"),
        cfg.get("mesh_base"),
        cfg["n_partitions"],
    )
    solution.mesh.metadata.reference_element = load_reference_element(cfg["reference_element"])
    return solution


def _set_solution_time(solution, value_seconds):
    solution.parameters.setdefault("switches", {})["steady"] = False
    solution.parameters.setdefault("time", {})["Current_time"] = float(value_seconds)
    solution.parameters.setdefault("adimensionalization", {})["time_scale"] = 1.0


def test_single_snapshot_imas_roundtrip_matches_sampled_fields(manifest_path, tmp_path):
    scenarios = scenario_map(manifest_path)
    cfg = scenarios["embedded_k_model"]
    require_scenario_data(cfg)

    solution = _load_solution_from_scenario(cfg)
    physics = solution.parameters["physics"]
    physics.pop("impurity_name", None)
    physics.pop("impurity_concentration", None)
    physics["n_impurities"] = 0
    solution.sources.cooling_factor("full")
    cooling_factor = solution.views.glob.sources.cooling_factor
    np.testing.assert_array_equal(cooling_factor, np.zeros_like(cooling_factor))
    grid = RectangularGrid2D.from_solution_bounds(solution, dr=0.05, dz=0.05)
    metadata = IMASExportMetadata(
        description="roundtrip single snapshot",
        shot=1,
        run=1,
        time=0.0,
        effective_energy_transfer=0.0,
        occurrence=0,
    )
    db_path = tmp_path / "single_snapshot_roundtrip.nc"

    write_imas_netcdf(solution, db_path, metadata, grid)

    summary, equilibrium, plasma = load_ids(db_path, occurrence=0)
    for ids in (summary, plasma):
        exported = json.loads(str(ids.code.parameters))
        assert exported["n_impurities"] == 0
        assert exported["impurity_names"] == []
        assert exported["impurity_concentrations"] == []
    actual_eq = equilibrium_slice(equilibrium, plasma, time_index=0)
    actual_plasma = plasma_slice(plasma, time_index=0)

    expected_eq = sample_equilibrium_fields(solution, grid)
    expected_plasma = sample_plasma_fields(solution, grid)

    assert np.allclose(actual_eq["psi"], expected_eq["psi"].reshape(grid.nr, grid.nz), equal_nan=True)
    assert np.allclose(actual_eq["br"], expected_eq["b_field_r"].reshape(grid.nr, grid.nz), equal_nan=True)
    assert np.allclose(actual_eq["bz"], expected_eq["b_field_z"].reshape(grid.nr, grid.nz), equal_nan=True)
    assert np.allclose(actual_eq["bphi"], expected_eq["b_field_phi"].reshape(grid.nr, grid.nz), equal_nan=True)
    if expected_eq["j_phi"] is not None:
        assert actual_eq["jphi"] is not None
        assert np.allclose(actual_eq["jphi"], expected_eq["j_phi"].reshape(grid.nr, grid.nz), equal_nan=True)

    assert np.allclose(actual_plasma["ne"], expected_plasma["n"], equal_nan=True)
    assert np.allclose(actual_plasma["te"], expected_plasma["te"], equal_nan=True)
    assert np.allclose(actual_plasma["ti"], expected_plasma["ti"], equal_nan=True)
    assert np.allclose(actual_plasma["u_par"], expected_plasma["u"], equal_nan=True)
    assert np.allclose(actual_plasma["nn"], expected_plasma["nn"], equal_nan=True)
    assert np.allclose(actual_plasma["psi"], expected_plasma["psi"], equal_nan=True)


def test_discharge_roundtrip_resolves_reused_grid_paths(manifest_path, tmp_path):
    scenarios = scenario_map(manifest_path)
    cfg = scenarios["embedded_k_model"]
    require_scenario_data(cfg)

    solutions = []
    for time_value in (0.0, 1.0, 2.0, 3.0):
        solution = _load_solution_from_scenario(cfg)
        _set_solution_time(solution, time_value)
        solution.parameters["physics"]["puff"] = (time_value + 1) * 1e20
        solution.parameters["physics"]["Zeff"] = time_value + 1
        solutions.append(solution)

    grid = RectangularGrid2D.from_solution_bounds(solutions[0], dr=0.06, dz=0.06)
    metadata = IMASExportMetadata(
        description="roundtrip discharge",
        shot=2,
        run=2,
        time=0.0,
        effective_energy_transfer=0.0,
        occurrence=0,
    )
    db_path = tmp_path / "discharge_roundtrip.nc"

    write_discharge_imas_netcdf(
        solutions,
        db_path,
        metadata,
        grid,
        time_getter=solution_time_seconds,
        sample_workers=1,
    )

    summary, equilibrium, plasma = load_ids(db_path, occurrence=0)
    np.testing.assert_array_equal(summary.gas_injection_rates.total.value, np.arange(1, 5) * 1e20)
    np.testing.assert_array_equal(plasma.global_quantities.z_eff_resistive.value, np.arange(1, 5))
    assert str(plasma.grid_ggd[1].path) == "#plasma_profiles:0/grid_ggd(1)"
    assert str(plasma.grid_ggd[3].path) == "#plasma_profiles:0/grid_ggd(1)"

    actual_eq = equilibrium_slice(equilibrium, plasma, time_index=3)
    actual_plasma = plasma_slice(plasma, time_index=3)

    expected_eq = sample_equilibrium_fields(solutions[3], grid)
    expected_plasma = sample_plasma_fields(solutions[3], grid)

    assert np.allclose(actual_eq["psi"], expected_eq["psi"].reshape(grid.nr, grid.nz), equal_nan=True)
    assert np.allclose(actual_eq["br"], expected_eq["b_field_r"].reshape(grid.nr, grid.nz), equal_nan=True)
    assert np.allclose(actual_eq["bz"], expected_eq["b_field_z"].reshape(grid.nr, grid.nz), equal_nan=True)
    assert np.allclose(actual_eq["bphi"], expected_eq["b_field_phi"].reshape(grid.nr, grid.nz), equal_nan=True)
    assert np.allclose(actual_plasma["ne"], expected_plasma["n"], equal_nan=True)
    assert np.allclose(actual_plasma["te"], expected_plasma["te"], equal_nan=True)
    assert np.allclose(actual_plasma["ti"], expected_plasma["ti"], equal_nan=True)
    assert np.allclose(actual_plasma["u_par"], expected_plasma["u"], equal_nan=True)
    assert np.allclose(actual_plasma["nn"], expected_plasma["nn"], equal_nan=True)
    assert np.allclose(actual_plasma["psi"], expected_plasma["psi"], equal_nan=True)


def test_append_access_layer_snapshots_preserves_each_puff_and_time(manifest_path, tmp_path):
    pytest.importorskip("imas_core")
    cfg = scenario_map(manifest_path)["embedded_k_model"]
    require_scenario_data(cfg)
    solution = _load_solution_from_scenario(cfg)
    grid = RectangularGrid2D.from_solution_bounds(solution, dr=0.1, dz=0.1)
    metadata = IMASExportMetadata("Live append", 1, 1, 0.0, 0.0)
    uri = f"imas:hdf5?path={tmp_path / 'entry'}"
    ids_names = ("summary", "equilibrium", "plasma_profiles")
    for time, puff in ((0.0, 1e20), (1.0, 2e20)):
        _set_solution_time(solution, time)
        solution.parameters["physics"]["puff"] = puff
        with imas.DBEntry(uri, "x" if time == 0.0 else "a") as entry:
            expected = ids_names
            if time == 1.0:
                # The previous call may have finished writing the summary before interruption.
                metadata.time = time
                entry.put_slice(build_summary_ids(solution, metadata))
                expected = ids_names[1:]
            assert append_solution_snapshot(entry, solution, metadata, grid) == expected
            assert append_solution_snapshot(entry, solution, metadata, grid) == ()

    with imas.DBEntry(uri, "r") as entry:
        summary = entry.get("summary")
        np.testing.assert_array_equal(summary.time.value, [0.0, 1.0])
        np.testing.assert_array_equal(summary.gas_injection_rates.total.value, [1e20, 2e20])
        eq, plasma = (
            entry.get_slice(name, 1.0, imas.ids_defs.CLOSEST_INTERP)
            for name in ("equilibrium", "plasma_profiles")
        )
        assert equilibrium_slice(eq, plasma)["time"] == 1.0
        expected = sample_plasma_fields(solution, grid)
        np.testing.assert_allclose(plasma_slice(plasma)["ne"], expected["n"], equal_nan=True)

    with imas.DBEntry(uri, "a") as entry:
        _set_solution_time(solution, 0.0)
        with pytest.raises(ValueError, match="later time"):
            append_solution_snapshot(entry, solution, metadata, grid)
