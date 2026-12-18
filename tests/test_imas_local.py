from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pytest

from hdg_postprocess.imas.dashboard import SolutionSeries
from hdg_postprocess.imas.catalog import inspect_imas_entries
from hdg_postprocess.imas_export import IMASExportMetadata, load_wall_mesh, native_wall_mesh, restore_wall_inputs
from hdg_postprocess.imas_export.wall import mesh_wall_surfaces
from hdg_postprocess.imas.local import (
    LiveIMASPublisher, RunProgress, local_parallelism, local_run_status, prepare_run_launcher,
    resume_local_run, stage_native_restart, start_local_run, stop_local_run,
)


def test_wall_roles_follow_saved_boundary_conditions():
    arrays = {"X": np.array([[1., 2., 2., 1.], [0., 0., 1., 1.]]),
              "Tb": np.array([[1, 2, 3, 4], [2, 3, 4, 1]]),
              "boundaryFlag": np.array([4, 2, 5, 6])}
    surfaces = dict(mesh_wall_surfaces(arrays, np.array([1, 56, 1, 55, 50, 50])))
    np.testing.assert_array_equal(surfaces["Pump"], [[1., 0.], [2., 0.]])
    np.testing.assert_array_equal(surfaces["Puff"], [[2., 0.], [2., 1.]])
    np.testing.assert_array_equal(surfaces["Wall"], [[2., 1.], [1., 1.], [1., 0.]])


def test_live_imas_publishing_waits_for_stable_files_and_catches_up_after_restart(tmp_path, project_root):
    imas = pytest.importorskip("imas")
    pytest.importorskip("imas_core")
    data = project_root / "demos" / "data"
    seed = data / "solutions" / "transport_1d.h5"
    reference = data / "reference_elements" / "reference_triangle_P4.mat"
    if not seed.is_file() or not reference.is_file():
        pytest.skip("The 1D transport demo solution and reference element are required")
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    geometry = tmp_path / "geometry.geo"
    geometry.write_text("// Recorded startup geometry\n")
    uri = f"imas:hdf5?path={tmp_path / 'entry'}"
    metadata = IMASExportMetadata("Live HDG test", 1, 99, 0.0, 0.0, machine="demo")

    def save(step, seconds, puff):
        path = outputs / f"Sol2D_test_{step:04d}.h5"
        copyfile(seed, path)
        with h5py.File(path, "r+") as data:
            params = data["simulation_parameters"]
            params["switches/steady"][...] = 0
            params["adimensionalization/time_scale"][...] = 1.0
            params["time/Current_time"][...] = seconds
            params["time/Current_time_seconds"] = [seconds]
            params["time/Current_time_step_number"][...] = step
            params["physics/puff"][...] = puff

    first = LiveIMASPublisher(tmp_path, uri, metadata, grid_spacing=0.15, legacy_reference=reference)
    assert first.publish_available() is None
    save(0, 5.0, 1e20)
    assert first.publish_available() is None
    assert first.publish_available() == 5.0
    with imas.DBEntry(uri, "r") as entry:
        assert entry.get_slice("summary", 5.0, imas.ids_defs.CLOSEST_INTERP).time[0] == 5.0

    save(1, 6.0, 2e20)
    # A new notebook kernel reconstructs the cursor and grid from IMAS.
    resumed = LiveIMASPublisher(tmp_path, uri, metadata, legacy_reference=reference)
    assert resumed.publish_available() is None
    assert resumed.publish_available() == 6.0
    assert resumed.publish_available() == 6.0
    assert resumed.grid == first.grid
    with imas.DBEntry(uri, "r") as entry:
        summary = entry.get("summary")
        for name in ("summary", "equilibrium", "plasma_profiles"):
            np.testing.assert_array_equal(entry.get(name).time.value, [5.0, 6.0])
        np.testing.assert_array_equal(summary.gas_injection_rates.total.value, [1e20, 2e20])
        assert entry.list_all_occurrences("wall") == [0]
        wall = entry.get("wall")
        wall.validate()
        assert {"Wall", "Pump", "Puff"} <= {str(unit.name) for unit in wall.description_2d[0].limiter.unit}

    selection, = inspect_imas_entries([dict(uri=uri, run=99, label="HDG")], ids_names=("wall",))
    payload = load_wall_mesh(selection)
    assert payload["solution_time_s"] == 5.0
    with h5py.File(seed, "r") as data:
        for key in ("X", "T", "Tb", "boundaryFlag"):
            np.testing.assert_array_equal(native_wall_mesh(payload)[key], data["mesh"][key][()])
    restored = tmp_path / "restored"
    restored.mkdir()
    assert restore_wall_inputs(payload, restored)["geometry.geo"].read_bytes() == geometry.read_bytes()


def test_local_start_stop_persists_status(tmp_path):
    pytest.importorskip("fcntl")
    pytest.importorskip("psutil")
    (tmp_path / "run.sh").write_text("sleep 30\n")
    process = start_local_run(tmp_path)
    try:
        assert local_run_status(tmp_path) == "running"
        with pytest.raises(ValueError, match="already run"):
            start_local_run(tmp_path)
        assert stop_local_run(tmp_path)
        assert local_run_status(tmp_path) == "stopped"
        assert not stop_local_run(tmp_path)
    finally:
        if process.poll() is None:
            stop_local_run(tmp_path)
        process.wait(timeout=5)


def test_retry_before_first_accepted_step_archives_previous_attempt(tmp_path):
    pytest.importorskip("fcntl")
    pytest.importorskip("psutil")
    (tmp_path / "run.sh").write_text("echo startup > run.log\nexit 1\n")
    (tmp_path / "param.txt").write_text("staged input")
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    assert start_local_run(tmp_path).wait(timeout=5) == 1
    with h5py.File(outputs / "Sol2D_test_0000.h5", "w") as data:
        data["mesh/T"] = [[1, 2, 3]]
        data["solution"] = [[1.0]]
        data["simulation_parameters/time/Current_time_seconds"] = [5.0]
        data["simulation_parameters/time/Current_time_step_number"] = [0]
    assert start_local_run(tmp_path).wait(timeout=5) == 1
    attempt, = (tmp_path / "attempts").iterdir()
    assert (attempt / "run.log").read_text() == "startup\n"
    assert (attempt / "outputs/Sol2D_test_0000.h5").is_file()
    assert not list(outputs.iterdir())
    assert (tmp_path / "param.txt").read_text() == "staged input"


def test_launcher_for_staged_run_uses_updated_solver_settings(tmp_path):
    pytest.importorskip("fcntl")
    original, _ = prepare_run_launcher(tmp_path, tmp_path / "first-solver", local=False,
                                       mpi_ranks=2, omp_threads=3, bind_openmpi=False)
    assert "first-solver" in original.read_text()
    current, _ = prepare_run_launcher(tmp_path, tmp_path / "next-solver", local=False,
                                      mpi_ranks=4, omp_threads=2, bind_openmpi=False)
    assert current == original
    assert "mpirun -n 4" in current.read_text() and "next-solver" in current.read_text()


@pytest.mark.parametrize("legacy_import", [False, True])
def test_native_restart_uses_latest_accepted_solution(tmp_path, legacy_import):
    f90nml = pytest.importorskip("f90nml")
    parent = tmp_path / "parent"
    outputs = parent / "outputs"
    outputs.mkdir(parents=True)
    (parent / "param.txt").write_text(
        "&SWITCH_LST readMeshFromSol=.false., set_2d_order=.true., import_diffusion_1d=.false. /\n"
        "&INPUT_LST field_path='equilibrium.h5', save_folder='outputs/', transport_model_path='transport.nml', diffusion_1d_path='' /\n"
        "&ADAPT_LST /\n&TIME_LST t_final=2.0 /\n&PHYS_LST density_source=1.59, Pohmic=4.8e-14, epn=2.5 /\n"
    )
    (parent / "mesh.msh").write_text("original mesh")
    (parent / "transport.nml").write_text(
        "&transport_model_1d_lst transport_model='prescribed', profile_path='profile.h5' /\n"
    )
    (parent / "profile.h5").write_bytes(b"prescribed transport")
    if legacy_import:
        legacy_deck = f90nml.read(parent / "param.txt")
        legacy_deck["switch_lst"].update(import_diffusion_1d=True, transport_1d=False)
        legacy_deck["input_lst"].update(diffusion_1d_path="profile.h5", transport_model_path="")
        legacy_deck.write(parent / "param.txt", force=True)
    with h5py.File(parent / "equilibrium.h5", "w") as data:
        data["time"] = [0.0, 3.0]
    for name, step, time in (("Sol2D_0000.h5", 0, 1.0), ("Sol2D_0001.h5", 1, 2.0),
                             ("Sol2D_0002_NR0004.h5", 2, 2.5)):
        with h5py.File(outputs / name, "w") as data:
            data["mesh/T"] = [[1, 2, 3]]
            data["solution"] = [[1.0]]
            data["simulation_parameters/time/Current_time_seconds"] = [time]
            data["simulation_parameters/time/Current_time_step_number"] = [step]
    with pytest.raises(ValueError, match="later than the saved time"):
        stage_native_restart(tmp_path / "no-progress", parent)
    restart = stage_native_restart(tmp_path / "resume", parent, stop=2.5)
    assert (restart / "restart.h5").read_bytes() == (outputs / "Sol2D_0001.h5").read_bytes()
    assert not list((restart / "outputs").iterdir())
    deck = f90nml.read(restart / "param.txt")
    assert deck["switch_lst"]["readmeshfromsol"]
    assert not deck["switch_lst"]["set_2d_order"]
    assert "import_diffusion_1d" not in deck["switch_lst"]
    assert "diffusion_1d_path" not in deck["input_lst"]
    assert "density_source" not in deck["phys_lst"] and "pohmic" not in deck["phys_lst"]
    assert deck["phys_lst"]["epn"] == 2.5
    assert deck["time_lst"]["t_final"] == 2.5
    assert (restart / "transport_profiles.h5").read_bytes() == (parent / "profile.h5").read_bytes()
    model = f90nml.read(restart / "transport_model.nml")["transport_model_1d_lst"]
    assert model["profile_path"] == "transport_profiles.h5"
    if legacy_import:
        assert deck["switch_lst"]["transport_1d"]
        assert model["profile_operation"] == "add"
        assert model["transport_region_policy"] == "legacy_all_regions"
        legacy_deck["switch_lst"]["transport_1d"] = True
        legacy_deck.write(parent / "param.txt", force=True)
        with pytest.raises(ValueError, match="requires separate review"):
            stage_native_restart(tmp_path / "combined", parent, stop=2.5)


def test_local_parallelism_respects_budget():
    layout = local_parallelism(core_budget=1)
    assert (layout.mpi_ranks, layout.omp_threads) == (1, 1)
    with pytest.raises(ValueError, match="exceeds the local core budget"):
        local_parallelism(core_budget=1, mpi_ranks=2)


@pytest.mark.parametrize("generated_mesh", [False, True])
@pytest.mark.parametrize("legacy_import", [False, True])
def test_resume_preserves_old_outputs_and_follows_new_steps_in_same_directory(tmp_path, generated_mesh, legacy_import):
    f90nml = pytest.importorskip("f90nml")
    pytest.importorskip("fcntl")
    pytest.importorskip("psutil")
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "param.txt").write_text(
        "&SWITCH_LST readMeshFromSol=.false., set_2d_order=.true. /\n"
        "&INPUT_LST field_path='equilibrium.h5', save_folder='outputs/' /\n"
        "&ADAPT_LST /\n&TIME_LST t_final=4.0 /\n"
    )
    if legacy_import:
        (tmp_path / "legacy.h5").write_bytes(b"legacy diffusion table")
        legacy_deck = f90nml.read(tmp_path / "param.txt")
        legacy_deck["switch_lst"].update(import_diffusion_1d=True, transport_1d=False)
        legacy_deck["input_lst"]["diffusion_1d_path"] = "legacy.h5"
        legacy_deck.write(tmp_path / "param.txt", force=True)
    mesh = tmp_path / ("res/mesh_from_geometry.msh" if generated_mesh else "mesh.msh")
    mesh.parent.mkdir(exist_ok=True)
    mesh.write_text("original mesh")
    with h5py.File(tmp_path / "equilibrium.h5", "w") as data:
        data["time"] = [0.0, 4.0]
    (tmp_path / "run.sh").write_text("printf 'original log\\n' > run.log\n")
    start_local_run(tmp_path).wait(timeout=5)
    for step in range(4):
        prefix = outputs / "Sol2D_mesh" if step < 2 else tmp_path / "fixture"
        with h5py.File(f"{prefix}_{step:04d}.h5", "w") as data:
            data["mesh/T"] = [[1, 2, 3]]
            data["solution"] = [[1.0]]
            data["simulation_parameters/time/Current_time_seconds"] = [float(step)]
            data["simulation_parameters/time/Current_time_step_number"] = [step]
    initial = next(outputs.glob("*_0000.h5"))
    initial_bytes = initial.read_bytes()
    with pytest.raises(ValueError, match="Use Resume local run"):
        start_local_run(tmp_path)

    launcher = tmp_path / "mpi"
    launcher.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
    launcher.chmod(0o755)
    executable = tmp_path / "solver"
    executable.write_text(
        '#!/bin/sh\ntest -f "$1" || exit 1\nstem=$(basename "$1" .msh)\n'
        'case "$2" in *_0001.h5) step=0002;; *_0002.h5) step=0003;; *) exit 1;; esac\n'
        'cp "$2" "outputs/Sol2D_${stem}_0000.h5"\n'
        'cp "fixture_${step}.h5" "outputs/Sol2D_${stem}_${step}.h5"\n'
        'printf "resumed\\n"\n'
    )
    executable.chmod(0o755)
    layout = local_parallelism(core_budget=1)
    series = SolutionSeries(outputs)
    for last_step in (2, 3):
        process = resume_local_run(tmp_path, executable, parallelism=layout,
                                   launcher=launcher, bind_openmpi=False)
        assert process.wait(timeout=5) == 0
        rows = series.scan()
        assert [row[0] for row in rows] == list(range(last_step + 1))
        assert rows[-1][1].stem.endswith(f"_{last_step:04d}")
    assert initial.read_bytes() == initial_bytes
    assert (tmp_path / "run.log").read_text() == "original log\nresumed\nresumed\n"
    deck = f90nml.read(tmp_path / "param.txt")
    assert deck["switch_lst"]["readmeshfromsol"]
    assert not f90nml.read(tmp_path / "param.initial.txt")["switch_lst"]["readmeshfromsol"]
    if legacy_import:
        assert deck["switch_lst"]["transport_1d"]
        assert "import_diffusion_1d" not in deck["switch_lst"]
        assert "diffusion_1d_path" not in deck["input_lst"]
        model = f90nml.read(tmp_path / deck["input_lst"]["transport_model_path"])["transport_model_1d_lst"]
        assert model["profile_operation"] == "add"
        assert model["transport_region_policy"] == "legacy_all_regions"
        assert model["profile_path"] == "legacy.h5"
        assert (tmp_path / model["profile_path"]).read_bytes() == (tmp_path / "legacy.h5").read_bytes()


def test_run_progress_keeps_retries_separate_from_accepted_steps(tmp_path):
    log = tmp_path / "run.log"
    initial = tmp_path / "Sol2D_0000.h5"
    with h5py.File(initial, "w") as h5:
        time = h5.create_group("simulation_parameters/time")
        time["Current_time_step_number"] = [0]
        time["Current_time_seconds"] = [4.0]
        time["Proposed_time_step_seconds"] = [0.01]
    log.write_text("Output written to file Sol2D_0000.h5\n * Time iteration = 1 *\n ***** NR iteration: 2")
    progress = RunProgress(tmp_path).refresh()
    assert progress.step == 1
    assert progress.accepted_step is None
    assert progress.newton_iteration is None
    assert progress.proposed_dt == pytest.approx(0.01)

    with log.open("a") as out:
        out.write(" *****\n NR physical admissibility recovery: refining from NR0001 (retry 1 of 3)\n")
    progress.refresh()
    assert progress.newton_iteration == 2
    assert progress.phase == "Mesh recovery"

    with log.open("a") as out:
        out.write(
            " * Time [s] = 4.01 *\n * Dt [s] = 1.0D-02 *\n"
            " * Time iteration = 2 *\n ***** NR iteration: 5 *****\n"
            " TIMESTEP REJECTED (1): Newton iteration limit reached\n"
            "   Timestep: 1.0E-02 -> 5.0E-03 s\n"
            " * Time iteration = 2 *\n ***** NR iteration: 1 *****\n"
        )
    progress.refresh()
    assert (progress.step, progress.newton_iteration) == (2, 1)
    assert (progress.accepted_step, progress.accepted_time, progress.accepted_dt) == (1, 4.01, 0.01)
    assert progress.proposed_dt == pytest.approx(0.005)

    with h5py.File(tmp_path / "Sol2D_0002.h5", "w") as h5:
        time = h5.create_group("simulation_parameters/time")
        time["Current_time_step_number"] = [2]
        time["Current_time_seconds"] = [4.015]
        time["Current_time_step"] = [5.0]
        time["Proposed_time_step_seconds"] = [0.006]
        h5["simulation_parameters/adimensionalization/time_scale"] = [0.001]
    with log.open("a") as out:
        out.write("Output written to file Sol2D_0002.h5\n")
    progress.refresh()
    assert (progress.accepted_step, progress.accepted_time, progress.accepted_dt) == (2, 4.015, 0.005)
    assert progress.proposed_dt == pytest.approx(0.006)
    assert progress.saved_at is not None

    with log.open("a") as out:
        out.write(" * Time iteration = 3 *\n * PROJECTING SOLUTION TO NEW MESH *\n")
    assert progress.refresh().phase == "Projecting solution to new mesh"

    with log.open("a") as out:
        out.write("mpirun noticed that process rank 1 with PID 0 on node example "
                  "exited on signal 11 (Segmentation fault).\n")
    assert progress.refresh().phase == "MPI rank 1 exited on signal 11 (Segmentation fault)"
    assert (progress.step, progress.accepted_step, progress.accepted_time) == (3, 2, 4.015)
