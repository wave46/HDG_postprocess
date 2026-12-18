"""Local notebook controls for staged HDG runs and native continuation."""

import asyncio
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Event

import h5py
import numpy as np

from .dashboard import SolutionSeries, _read_solution, _scalar
from ..imas_export import RectangularGrid2D, append_solution_snapshot, solution_time_seconds
from ..imas_export.wall import put_run_wall, run_wall_surfaces
from .input import (
    _TRANSIENT_INPUTS, _copy_transport_model, _migrate_legacy_diffusion,
    _remove_retired_parameters, write_run_launcher,
)
from ..core.solution.plasma_sources import ionization_ion_energy_fraction


@dataclass(frozen=True)
class LocalParallelism:
    physical_cores: int
    core_budget: int
    mpi_ranks: int
    omp_threads: int

    @property
    def openmpi_options(self):
        return ("--map-by", f"slot:PE={self.omp_threads}", "--bind-to", "core")


def local_parallelism(*, mpi_ranks=None, omp_threads=None, core_budget=None, reserve_cores=2):
    """Choose a conservative local layout within the CPUs available to the process."""
    if reserve_cores is None:
        raise ValueError("Reserved cores must be a nonnegative integer")
    for label, count in (("MPI ranks", mpi_ranks), ("OpenMP threads", omp_threads),
                         ("Core budget", core_budget), ("Reserved cores", reserve_cores)):
        if count is not None and (type(count) is not int or count < (0 if label == "Reserved cores" else 1)):
            raise ValueError(f"{label} must be a valid whole number of cores or processes")
    logical = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)
    physical = set()
    for cpu in logical:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            physical.add(((topology / "physical_package_id").read_text(),
                          (topology / "core_id").read_text()))
        except OSError:
            physical.add(cpu)
    cores = len(physical)
    if core_budget is None:
        core_budget = max(1, cores - reserve_cores)
    if core_budget > cores:
        raise ValueError(f"Local core budget exceeds the {cores} available physical cores")
    if mpi_ranks is None:
        mpi_ranks = min(4, core_budget // (omp_threads or 1)) or 1
    if omp_threads is None:
        omp_threads = max(1, min(3, core_budget // mpi_ranks))
    if mpi_ranks * omp_threads > core_budget:
        raise ValueError("MPI ranks × OpenMP threads exceeds the local core budget")
    return LocalParallelism(cores, core_budget, mpi_ranks, omp_threads)


def prepare_run_launcher(directory, solver, *, environment=None, launcher="mpirun",
                         mpi_ranks=None, omp_threads=None, core_budget=None,
                         local=True, bind_openmpi=True):
    """Choose ranks and threads, and create the launcher for a staged run."""
    directory = Path(directory).resolve()
    launcher_path = directory / "run.sh"
    if solver is None:
        return (launcher_path if launcher_path.is_file() else None), None
    parallel = None
    if local:
        parallel = local_parallelism(mpi_ranks=mpi_ranks, omp_threads=omp_threads, core_budget=core_budget)
        mpi_ranks, omp_threads = parallel.mpi_ranks, parallel.omp_threads
    with _lock(directory):
        record = _record(directory)
        if _running_process(record) is not None or (not record and (directory / "run.log").exists()):
            return (launcher_path if launcher_path.is_file() else None), parallel
        if mpi_ranks is None or omp_threads is None:
            raise ValueError("Enter both MPI ranks and OpenMP threads for the allocation")
        options = ("--map-by", f"slot:PE={omp_threads}", "--bind-to", "core") if bind_openmpi else ()
        launcher_path = write_run_launcher(directory, solver, mpi_ranks=mpi_ranks, omp_threads=omp_threads,
                                           launcher=launcher, environment=environment, mpi_options=options,
                                           replace=launcher_path.is_file())
    return launcher_path, parallel


def load_staged_run_preview(directory):
    """Use the staged controls and actual wall when reopening an existing run."""
    import f90nml
    from .input import load_equilibrium_file, read_control_trace, read_heating_trace

    directory = Path(directory)
    deck = f90nml.read(directory / "param.txt")
    inputs = deck["input_lst"]
    equilibrium = load_equilibrium_file(directory / inputs["field_path"])
    window = (deck["time_lst"]["t_start"], deck["time_lst"]["t_final"])
    traces = {}
    if inputs.get("target_density_path"):
        time, density = read_control_trace(directory / inputs["target_density_path"], "target_density")
        traces["Line density"] = time, density / 2
    for key, label in (("puff", "Puff"), ("zeff", "Effective charge")):
        if inputs.get(key + "_path"):
            traces[label] = read_control_trace(directory / inputs[key + "_path"], key)
        else:
            traces[label] = window, [deck["phys_lst"][key]] * 2
    if inputs.get("external_heating_path"):
        traces["Heating"] = read_heating_trace(directory / inputs["external_heating_path"])
    surfaces = run_wall_surfaces(directory) if SolutionSeries(directory / "outputs").scan() else []
    return equilibrium, traces, [outline for _, outline in surfaces]


_RECORD = ".local-process.json"
_EXIT = ".local-exit"


class LiveIMASPublisher:
    """Follow a run's native outputs and append to a dedicated Access Layer entry."""

    def __init__(self, directory, uri, metadata, *, grid_spacing=0.03, legacy_reference=None):
        if not uri.startswith("imas:"):
            raise ValueError("Live export requires an IMAS Access Layer URI, such as imas:hdf5?path=...")
        if not np.isfinite(grid_spacing) or grid_spacing <= 0:
            raise ValueError("Live export grid spacing must be positive and finite")
        self.series = SolutionSeries(Path(directory) / "outputs")
        self.uri = uri
        self.metadata = metadata
        self.grid_spacing = grid_spacing
        self.legacy_reference = legacy_reference
        self.latest = None
        self.grid = None
        self._opened = False
        self._signatures = {}

    def _resume(self, entry):
        occurrence = self.metadata.occurrence
        times = []
        for name in ("summary", "equilibrium", "plasma_profiles"):
            if occurrence not in entry.list_all_occurrences(name):
                times.append(None)
                continue
            ids = entry.get(name, occurrence, lazy=True)
            parameters = json.loads(str(ids.code.parameters))
            if name == "summary" and (
                str(ids.description) != self.metadata.description
                or int(ids.pulse) != self.metadata.shot
                or str(ids.machine) != self.metadata.machine
                or parameters.get("export_run") != self.metadata.run
            ):
                raise ValueError("Choose a dedicated output entry or occurrence for this run")
            if name == "plasma_profiles":
                r_min, r_max = parameters["grid_r_range_m"]
                z_min, z_max = parameters["grid_z_range_m"]
                nr, nz = parameters["grid_shape"]
                self.grid = RectangularGrid2D(r_min, r_max, nr, z_min, z_max, nz)
            times.append(float(ids.time[-1]) if len(ids.time) else None)
        if all(time is not None for time in times):
            self.latest = min(times)
        put_run_wall(entry, self.series.directory.parent, occurrence=occurrence)
        self._opened = True

    def publish_available(self, stop=None):
        """Publish files that have been readable and stable across two scans."""
        import imas

        stable = []
        signatures = {}
        for seconds, path, _ in self.series.scan():
            if self.latest is not None and seconds <= self.latest:
                continue
            try:
                stat = path.stat()
            except FileNotFoundError:
                break
            signatures[path] = stat.st_size, stat.st_mtime_ns
            stable.append((seconds, path))
        previous, self._signatures = self._signatures, signatures

        for seconds, path in stable:
            if (stop is not None and stop.is_set()) or previous.get(path) != signatures[path]:
                break
            if not self._opened:
                with imas.DBEntry(self.uri, "a") as entry:
                    self._resume(entry)
            if self.latest is not None and seconds <= self.latest:
                continue
            try:
                solution = _read_solution(path, self.legacy_reference)
                stat = path.stat()
            except OSError:
                break
            if (stat.st_size, stat.st_mtime_ns) != signatures[path]:
                break
            with imas.DBEntry(self.uri, "a") as entry:
                if self.grid is None:
                    self.grid = RectangularGrid2D.from_solution_bounds(
                        solution, dr=self.grid_spacing, dz=self.grid_spacing,
                    )
                metadata = self.metadata
                physics = solution.parameters.get("physics", {})
                if "ionization_ion_energy_fraction" in physics or "R_E" in physics:
                    metadata = replace(metadata, effective_energy_transfer=ionization_ion_energy_fraction(solution))
                append_solution_snapshot(entry, solution, metadata, self.grid)
            self.latest = solution_time_seconds(solution)
        return self.latest


def live_imas_widget(publisher, *, refresh_seconds=5, previous_task=None):
    """Start background publishing and return the panel and a stop callback."""
    import ipywidgets as widgets

    loop = asyncio.get_running_loop()
    paused = Event()
    status = widgets.Label(value="Waiting for saved HDG solutions")
    toggle = widgets.ToggleButton(value=True, description="Publish to IMAS", icon="upload")
    wake = asyncio.Event()

    async def follow():
        try:
            if previous_task is not None:
                await previous_task
            while not paused.is_set():
                latest = await loop.run_in_executor(None, publisher.publish_available, paused)
                if latest is not None:
                    status.value = f"Last IMAS time {latest:.15g} s"
                try:
                    await asyncio.wait_for(wake.wait(), timeout=refresh_seconds)
                except asyncio.TimeoutError:
                    pass
        except Exception as exc:
            status.value = f"IMAS publishing stopped · {exc}"
            toggle.value = False

    task = loop.create_task(follow())

    def set_publishing(change):
        nonlocal task
        if change["new"]:
            paused.clear()
            wake.clear()
            if task.done():
                task = loop.create_task(follow())
        else:
            paused.set()
            wake.set()

    def stop():
        toggle.disabled = True
        toggle.value = False
        return task

    toggle.observe(set_publishing, names="value")
    return widgets.VBox((widgets.Label(value=publisher.uri), widgets.HBox((toggle, status)))), stop


@contextmanager
def _lock(directory):
    import fcntl

    with (directory / ".local-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _record(directory):
    path = directory / _RECORD
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _save_record(directory, record):
    pending = directory / (_RECORD + ".tmp")
    pending.write_text(json.dumps(record), encoding="utf-8")
    pending.replace(directory / _RECORD)


def _running_process(record):
    if not record or record.get("stopped"):
        return None
    import psutil

    try:
        process = psutil.Process(record["pid"])
        if (process.create_time() == record["created"] and process.status() != psutil.STATUS_ZOMBIE
                and os.getpgid(process.pid) == process.pid):
            return process
    except (psutil.NoSuchProcess, ProcessLookupError):
        pass
    return None


def local_run_status(directory):
    """Report the status of a notebook-launched run, including across kernel restarts."""
    directory = Path(directory)
    record = _record(directory)
    if _running_process(record) is not None:
        return "running"
    if record.get("stopped"):
        return "stopped"
    exit_file = directory / _EXIT
    if exit_file.is_file():
        result = exit_file.read_text().strip()
        return "completed" if result == "0" else f"exited with status {result}"
    if record or (directory / "run.log").exists():
        return "no notebook-managed process is running"
    return "staged"


_LOG_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
_LOG_EVENT = re.compile(
    rf"\*\s*Time iteration\s*=\s*(?P<step>\d+)"
    rf"|\*+\s*NR iteration:\s*(?P<newton>\d+)"
    rf"|\*\s*Time\s*\[s\]\s*=\s*(?P<accepted_time>{_LOG_NUMBER})"
    rf"|\*\s*Dt\s*\[s\]\s*=\s*(?P<accepted_dt>{_LOG_NUMBER})"
    rf"|(?:TIMESTEP INCREASED at .*|Timestep:)\s+.*->\s*(?P<proposal>{_LOG_NUMBER})\s+s"
    rf"|Output written to file\s+(?P<solution>.+\.h5)"
    rf"|(?P<recovery>.* recovery: refining from .+)"
    rf"|(?P<projection>\*\s*PROJECTING SOLUTION TO NEW MESH\s*\*)"
    rf"|.*noticed that process rank (?P<mpi_rank>\d+)\b.*? "
    rf"(?P<mpi_failure>exited on signal \d+(?: \([^)]+\))?)"
    rf"|(?P<finished>Elapsed run-time = .*)",
    re.IGNORECASE,
)


class RunProgress:
    """Read solver progress from new log lines and completed solution metadata."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self._reset()

    def _reset(self):
        self._file_id = None
        self._offset = 0
        self.log_updated = None
        self.step = self.newton_iteration = None
        self.accepted_step = self.accepted_time = self.accepted_dt = self.saved_at = None
        self.proposed_dt = None
        self.phase = "Waiting for solver output"

    def refresh(self):
        try:
            log = (self.directory / "run.log").open("rb")
        except FileNotFoundError:
            return self
        with log:
            stat = os.fstat(log.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if identity != self._file_id or stat.st_size < self._offset:
                self._reset()
                self._file_id = identity
            log.seek(self._offset)
            for line in log:
                if not line.endswith(b"\n"):
                    break
                self._offset += len(line)
                self._read_line(line.decode(errors="replace").strip())
            self.log_updated = datetime.fromtimestamp(stat.st_mtime)
        return self

    def _read_line(self, line):
        event = _LOG_EVENT.match(line)
        if event is None:
            return
        field = event.lastgroup
        value = event[field]
        if field == "solution":
            self._read_solution(self.directory / value)
        elif field == "step":
            self.step = int(value)
            self.newton_iteration = None
            self.phase = "Starting timestep"
        elif field == "newton":
            self.newton_iteration = int(value)
            self.phase = "Newton solve"
        elif field == "recovery":
            self.phase = "Mesh recovery"
        elif field == "projection":
            self.phase = "Projecting solution to new mesh"
        elif field == "mpi_failure":
            self.phase = f"MPI rank {event['mpi_rank']} {value}"
        elif field == "finished":
            self.phase = "Solver finished"
        else:
            seconds = float(value.replace("D", "E").replace("d", "e"))
            if field == "accepted_time":
                self.accepted_step = self.step
                self.accepted_time = seconds
                self.accepted_dt = self.saved_at = None
                self.phase = "Step accepted"
            elif field == "accepted_dt":
                self.accepted_dt = seconds
            else:
                self.proposed_dt = seconds
                if line.lower().startswith("timestep:"):
                    self.phase = "Retrying timestep"

    def _read_solution(self, path):
        time = "simulation_parameters/time/"
        try:
            with h5py.File(path, "r") as h5:
                step = _scalar(h5, time + "Current_time_step_number")
                seconds = _scalar(h5, time + "Current_time_seconds")
                proposed = _scalar(h5, time + "Proposed_time_step_seconds")
                scale = _scalar(h5, "simulation_parameters/adimensionalization/time_scale")
                dt = scale * _scalar(h5, time + "Current_time_step")
            saved_at = datetime.fromtimestamp(path.stat().st_mtime)
        except (OSError, ValueError):
            return
        if np.isfinite(proposed):
            self.proposed_dt = proposed
        # Step zero is the initial state. Later files supplement sparse log output.
        if not (np.isfinite(step) and step > 0 and np.isfinite(seconds)):
            return
        if self.accepted_step is None or step >= self.accepted_step:
            if self.accepted_step != step:
                self.phase = "Step accepted"
                self.accepted_dt = None
            self.accepted_step, self.accepted_time = int(step), seconds
            if np.isfinite(dt):
                self.accepted_dt = dt
            self.saved_at = saved_at


def run_progress_widget(directory, *, refresh_seconds=5):
    """Watch a staged or running directory without owning its solver process."""
    import ipywidgets as widgets

    progress = RunProgress(directory)
    phase, accepted, updated = widgets.Label(), widgets.Label(), widgets.Label()
    stop = widgets.Button(description="Stop progress refresh")

    def seconds(value):
        return "—" if value is None else f"{value:.9g} s"

    def update():
        progress.refresh()
        status = progress.phase
        exit_file = progress.directory / _EXIT
        if _record(progress.directory).get("stopped"):
            status = "Stopped"
        elif exit_file.exists():
            result = exit_file.read_text().strip()
            status = "Completed" if result == "0" else f"Exited with status {result or 'pending'}"
            if result and result != "0" and progress.phase.startswith("MPI rank "):
                status = f"{status} · {progress.phase}"
        phase.value = " · ".join((
            status,
            f"Step {progress.step if progress.step is not None else '—'}",
            f"Newton iteration {progress.newton_iteration if progress.newton_iteration is not None else '—'}",
            f"Proposed Δt {seconds(progress.proposed_dt)}",
        ))
        if progress.accepted_time is None:
            accepted.value = "Waiting for the first accepted step"
        else:
            accepted.value = (
                f"Last accepted step {progress.accepted_step} at {seconds(progress.accepted_time)}"
                f" · Δt {seconds(progress.accepted_dt)}"
            )
            if progress.saved_at is not None:
                accepted.value += f" · Solution saved {progress.saved_at:%H:%M:%S}"
        updated.value = f"Last solver log update {progress.log_updated:%H:%M:%S}" if progress.log_updated else ""

    async def poll():
        while True:
            await asyncio.sleep(refresh_seconds)
            update()

    update()
    task = asyncio.get_running_loop().create_task(poll())

    def stop_polling(_):
        task.cancel()
        stop.disabled = True

    stop.on_click(stop_polling)
    return widgets.VBox((phase, accepted, updated, stop))


def start_local_run(directory):
    """Start the staged run, or retry a notebook run that has no accepted solution."""
    directory = Path(directory).resolve()
    with _lock(directory):
        if not (directory / "run.sh").is_file():
            raise FileNotFoundError(directory / "run.sh")
        record = _record(directory)
        if _running_process(record) is not None:
            raise ValueError("This run is already running")
        if record or (directory / "run.log").exists() or any((directory / "outputs").glob("*.h5")):
            if _latest_accepted_solution(directory) is not None:
                raise ValueError("Use Resume local run to continue from the latest accepted timestep")
            if not (record.get("stopped") or (record and (directory / _EXIT).is_file())):
                raise ValueError("Choose a new run directory. The previous launch did not record its exit.")
            _archive_startup_attempt(directory)
        return _launch_local_run(directory, "run.sh")


def _archive_startup_attempt(directory):
    """Keep the previous output and recreate empty solver work directories."""
    archive = directory / "attempts" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    archive.mkdir(parents=True)
    generated = ("run.log", "launcher.log", _RECORD, _EXIT, "outputs", "res")
    paths = [directory / name for name in generated]
    paths.extend(path for path in directory.glob("mesh_*_*.h5")
                 if re.fullmatch(r"mesh_\d+_\d+\.h5", path.name))
    with ExitStack() as rollback:
        rollback.callback(archive.rmdir)
        for path in paths:
            if path.exists():
                saved = path.rename(archive / path.name)
                rollback.callback(saved.rename, path)
        for name in ("outputs", "res"):
            path = directory / name
            path.mkdir()
            rollback.callback(path.rmdir)
        rollback.pop_all()


def _launch_local_run(directory, script, *, append=False):
    import psutil

    if not (directory / script).is_file():
        raise FileNotFoundError(directory / script)
    with (directory / "launcher.log").open("a" if append else "x") as log:
        process = subprocess.Popen(
            ["bash", "-c", f'bash "$1"; status=$?; printf "%s\\n" "$status" > {_EXIT}; exit "$status"',
             "hdg", script],
            cwd=directory, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _save_record(directory, {"pid": process.pid, "created": psutil.Process(process.pid).create_time()})
    return process


def stop_local_run(directory):
    """Terminate a notebook-managed MPI job and its children to release the cores."""
    import psutil

    directory = Path(directory).resolve()
    with _lock(directory):
        record = _record(directory)
        process = _running_process(record)
        if process is None:
            return False
        children = process.children(recursive=True)
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        _, survivors = psutil.wait_procs([process, *children], timeout=8)
        for survivor in survivors:
            try:
                survivor.kill()
            except psutil.NoSuchProcess:
                pass
        _, survivors = psutil.wait_procs(survivors, timeout=3)
        for survivor in survivors:
            try:
                if survivor.status() != psutil.STATUS_ZOMBIE:
                    raise RuntimeError("Some processes are still running. Check the launcher log.")
            except psutil.NoSuchProcess:
                pass
        _save_record(directory, {**record, "stopped": True})
    return True


def _accepted_time(path):
    with h5py.File(path, "r") as h5:
        if "mesh/T" not in h5 or "solution" not in h5 or "_NR" in path.stem:
            raise ValueError("Use a saved HDG solution with its mesh, with no Newton suffix")
        time = _scalar(h5, "simulation_parameters/time/Current_time_seconds")
        step = _scalar(h5, "simulation_parameters/time/Current_time_step_number")
        if not np.isfinite([time, step]).all() or step <= 0:
            raise ValueError("Use a solution from an accepted physical timestep")
        return time


def _latest_accepted_solution(directory):
    for _, path, _ in reversed(SolutionSeries(directory / "outputs").scan()):
        try:
            _accepted_time(path)
        except (OSError, ValueError):
            continue
        return path
    return None


def _restart_inputs(previous_run, checkpoint, stop, *, rebase_paths=True):
    import f90nml

    if _running_process(_record(previous_run)) is not None:
        raise ValueError("Stop the running job before staging its restart")
    if checkpoint is None:
        checkpoint = _latest_accepted_solution(previous_run)
        if checkpoint is None and (previous_run / "restart.h5").is_file():
            checkpoint = previous_run / "restart.h5"
        if checkpoint is None:
            raise ValueError("The run has no accepted timestep yet")
    checkpoint = Path(checkpoint).resolve()
    time = _accepted_time(checkpoint)
    deck = f90nml.read(previous_run / "param.txt")
    _remove_retired_parameters(deck)
    migrated_model = _migrate_legacy_diffusion(deck, previous_run)
    time_settings = deck["time_lst"]
    final = float(time_settings["t_final"] if stop is None else stop)
    if not np.isfinite(final) or final <= time:
        raise ValueError(f"Choose a restart end time later than the saved time ({time:.12g} s)")
    time_settings["t_final"] = final
    deck["switch_lst"].update(readmeshfromsol=True, set_2d_order=False)
    deck["input_lst"]["save_folder"] = "outputs/"

    file_inputs = {
        "field_path": ("input_lst", "equilibrium.h5"),
        "jtor_path": ("input_lst", "current.h5"),
        **_TRANSIENT_INPUTS,
    }
    mesh = previous_run / "mesh.msh"
    if not mesh.is_file():
        mesh = previous_run / "res/mesh_from_geometry.msh"
    files = {"mesh.msh": mesh, "restart.h5": checkpoint}
    for key, (group, filename) in file_inputs.items():
        if key == "transport_model_path" and migrated_model is not None:
            files[filename] = migrated_model
            continue
        if group is not None and (path := deck[group].get(key)):
            files[filename] = previous_run / path
            if rebase_paths:
                deck[group][key] = filename
    if "impurity_model.nml" in files:
        model = f90nml.read(files["impurity_model.nml"])
        trace = model["impurity_radiation_lst"].get("impurity_concentration_path")
        if trace == "impurity_concentration.h5":
            files[trace] = previous_run / trace
    reference = previous_run / "positionFeketeNodesTri2D.h5"
    if reference.is_file():
        files[reference.name] = reference
    for name in ("equilibrium.h5", "target_density.h5", "target_density_xpr.h5",
                 "puff.h5", "zeff.h5", "heating.h5", "impurity_concentration.h5"):
        if name in files:
            with h5py.File(files[name], "r") as h5:
                times = h5["time"][:]
            if times.size > 1 and (time < times[0] - 1e-10 or final > times[-1] + 1e-10):
                raise ValueError(f"{name} does not cover the requested continuation window")
    return deck, files


def stage_native_restart(directory, previous_run, *, checkpoint=None, stop=None):
    """Copy the staged inputs and an accepted HDG solution to a fresh run directory."""
    directory, previous_run = Path(directory).resolve(), Path(previous_run).resolve()
    deck, files = _restart_inputs(previous_run, checkpoint, stop)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / directory.name
        staging.mkdir()
        (staging / "outputs").mkdir()
        (staging / "res").mkdir()
        for name, path in files.items():
            if name == "transport_model.nml":
                _copy_transport_model(path, staging, profile_directory=previous_run)
            else:
                copyfile(path, staging / name)
        deck.write(staging / "param.txt")
        staging.rename(directory)
    return directory


def resume_local_run(directory, executable, *, stop=None, environment=None, launcher="mpirun",
                     parallelism=None, bind_openmpi=True):
    """Resume the latest accepted state in its original notebook-managed run directory."""
    directory = Path(directory).resolve()
    layout = parallelism or local_parallelism()
    with _lock(directory):
        if not _record(directory):
            raise ValueError("Resume requires a run started with the local notebook controls")
        deck, files = _restart_inputs(directory, None, stop, rebase_paths=False)
        name = f"resume-{datetime.now():%Y%m%d-%H%M%S-%f}"
        # A legacy profile already exists in this run directory. Keep it and
        # write a new transport namelist without overwriting any former inputs.
        transport = files.get("transport_model.nml")
        if transport is not None and not isinstance(transport, Path):
            model_name = f"{name}-transport.nml"
            settings = transport["transport_model_1d_lst"]
            profile = Path(settings["profile_path"])
            try:
                settings["profile_path"] = str(profile.relative_to(directory))
            except ValueError:
                # An external profile may already use an absolute path.
                pass
            transport.write(directory / model_name)
            deck["input_lst"]["transport_model_path"] = model_name
        mesh_alias = directory / f"{name}.msh"
        # The solver derives its output stem from the mesh argument and writes
        # a startup solution numbered zero on each launch.
        mesh_alias.symlink_to(files["mesh.msh"].relative_to(directory))
        script = write_run_launcher(
            directory, executable, launcher=launcher, environment=environment,
            mpi_ranks=layout.mpi_ranks, omp_threads=layout.omp_threads,
            mpi_options=layout.openmpi_options if bind_openmpi else (),
            restart=files["restart.h5"], mesh_name=mesh_alias.name,
            script_name=f"{name}.sh", append_log=True,
        )
        previous_deck = directory / "param.txt"
        original_deck = directory / "param.initial.txt"
        if not original_deck.exists():
            copyfile(previous_deck, original_deck)
        with TemporaryDirectory(dir=directory) as temporary:
            prospective_deck = Path(temporary) / "param.txt"
            deck.write(prospective_deck)
            saved_deck = Path(temporary) / "previous.txt"
            copyfile(previous_deck, saved_deck)
            prospective_deck.replace(previous_deck)
            exit_file = directory / _EXIT
            previous_exit = exit_file.read_bytes() if exit_file.exists() else None
            exit_file.unlink(missing_ok=True)
            try:
                return _launch_local_run(directory, script.name, append=True)
            except OSError:
                saved_deck.replace(previous_deck)
                if previous_exit is not None:
                    exit_file.write_bytes(previous_exit)
                raise


def local_run_controls(directory, executable, *, environment=None, launcher="mpirun",
                       parallelism=None, bind_openmpi=True):
    """Return a notebook control panel for the same directory as the dashboard."""
    import ipywidgets as widgets

    directory = Path(directory).expanduser().resolve()
    layout = parallelism or local_parallelism()
    run_path = widgets.Label(value=str(directory), description="Run directory")
    budget = widgets.IntText(value=layout.core_budget, description="Restart cores",
                             style={"description_width": "110px"})
    end = widgets.Text(description="End time [s]", placeholder="Keep the staged end time",
                       style={"description_width": "110px"})
    start = widgets.Button(description="Start / retry", icon="play")
    stop = widgets.Button(description="Stop local run", icon="stop")
    restart = widgets.Button(description="Resume local run", icon="repeat")
    refresh = widgets.Button(description="Refresh status", icon="refresh")
    output = widgets.Output()

    def show(action=None):
        output.clear_output(wait=True)
        with output:
            try:
                if not (directory / "param.txt").is_file():
                    raise FileNotFoundError(f"No staged HDG run at {directory}. Rerun Stage and launch.")
                if action is not None:
                    action()
                print(local_run_status(directory))
            except (OSError, ValueError, RuntimeError) as exc:
                print(str(exc))

    def start_selected():
        process = start_local_run(directory)
        print(f"Started local solver PID {process.pid}")

    def stop_selected():
        if stop_local_run(directory):
            print("Stopped the notebook-managed MPI job")
        else:
            print("No notebook-managed MPI job is running for this directory")

    def restart_selected():
        ranks = max(1, min(layout.mpi_ranks, budget.value))
        threads = max(1, min(layout.omp_threads, budget.value // ranks))
        chosen = local_parallelism(mpi_ranks=ranks, omp_threads=threads, core_budget=budget.value)
        process = resume_local_run(
            directory, executable, launcher=launcher, environment=environment,
            parallelism=chosen, bind_openmpi=bind_openmpi,
            stop=float(end.value) if end.value.strip() else None,
        )
        print(f"Restarted PID {process.pid} with {chosen.mpi_ranks} MPI ranks × {chosen.omp_threads} threads")

    start.on_click(lambda _: show(start_selected))
    stop.on_click(lambda _: show(stop_selected))
    restart.on_click(lambda _: show(restart_selected))
    refresh.on_click(lambda _: show())
    restart.disabled = executable is None
    show()
    return widgets.VBox((run_path, widgets.HBox((budget, end)),
                         widgets.HBox((start, stop, restart, refresh)), output))
