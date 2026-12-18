# IMAS and SolEdge-HDG demos

From the repository root, install the package and select this environment as your Jupyter kernel. The notebooks have been exercised with Python 3.12.

```bash
python -m pip install -e '.[imas,imas-input,imas-dashboard]' ipykernel
```

A netCDF DBEntry works with IMAS-Python. For an HDF5 IMAS tree, use an environment with the IMAS Access Layer or install the `imas-core` package if it is available for your platform. [IMAS-Python data entry guide](https://imas-python.readthedocs.io/en/stable/intro.html)

## Supplied files

Place the separately supplied files under `demos/data/`, preserving the directory layout.

| Path under `demos/data/` | Used for |
| --- | --- |
| `imas/imas_demo.nc` | One IMAS entry with equilibrium and wall data. Core profiles, interferometry, and power traces are optional. |
| `imas/param.txt` | Solver input template for the adaptive Ohmic run. |
| `imas/mesh.msh`, `imas/geometry.geo` | Tagged P8 initial mesh and geometry for adaptation. |
| `imas/transport_model.nml` | Solver transport template for the reduced 1D model. |
| `imas/replay/outputs/Sol2D_replay_0000.h5` through `Sol2D_replay_0004.h5` | Five retained full solutions for replay. |
| `imas/replay/equilibrium.h5`, `target_density.h5`, `trace_history.npz` | Archived driving equilibrium, density target and full scalar history. |
| `imas/replay/param.txt`, `transport_model.nml`, `reference_triangle_P8.mat` | Archived physics settings and the reference element used by the legacy-format replay solutions. |
| `imas/reader/imas_single_case.nc`, `puff_scan.nc`, `full_discharge.nc` | Optional standalone IMAS reader and colormap examples. |

The default path uses one entry. Set `HDG_IMAS_ENTRY` to choose another netCDF path or an IMAS URI. Set the machine, database directory and shot in the notebook for your data. A legacy HDF5 database uses the layout `<root>/<database>/<version>/<shot>/<run>/`.

The [reader basics](imas_reader_basics.ipynb) and [colormap](imas_reader_colormaps.ipynb) notebooks use the supplied exports under `demos/data/imas/reader/`. They include `imas_single_case.nc`, `puff_scan.nc` with two individual feedback states stored as occurrences, and `full_discharge.nc` with both states on the time axis.

## Run the notebooks

- [Cold start](imas_cold_start.ipynb) previews the inputs and stages the adaptive Ohmic run under `demos/runs/imas-ohmic-kd12/`. Use **Run All**. Set `HDG_SOLVER` to a 2D PETSc build or put one on your PATH, then press **Start / retry** or run the printed command. Set `HDG_SOLVER_ENV` or `HDG_MPI_LAUNCHER` if needed. For a PaStiX build, set `overrides['lssolv_lst'] = {'sollib': 1}`. For a short trial, set `duration_s = 0.001`.
- [Replay](imas_replay.ipynb) opens the saved run automatically. Before you have a run, it uses the supplied Ohmic transient with 1D transport and density feedback. Five full solutions show the evolving profiles and mesh, and the 0D traces use all saved times. It writes the export to `demos/runs/imas-ohmic-kd12/hdg_rectangular.nc` or `demos/runs/imas-replay/hdg_rectangular.nc` for the supplied run. The cell reopens an existing export. Choose a new output path and enable `export` to write newer solutions. Set `run_directory` to inspect a different saved run.

Set the executable and environment in **Solver and mesh startup**, before the preview. For example, use `/path/to/MHDG/lib/MHDG-NGammaTiTeNeutral-parall-2D` and, if the build needs it, `/path/to/MHDG/lib/Make.inc/init_vars_libs.sh`. Set the run directory in **Stage and launch**. You can also set `HDG_RUN_DIRECTORY`, `HDG_SOLVER`, and `HDG_SOLVER_ENV` before starting Jupyter. Choosing a new folder stages the current inputs. Choosing an existing run uses its saved inputs. Rerun **Stage and launch** and **Monitor the run** after changing the folder.

**Start / retry** starts from the staged inputs. A stopped or failed notebook-managed launch with no accepted timestep can retry in the same folder. Its previous logs and outputs move to `attempts/`. **Resume local run** continues from the latest accepted solution in the same folder. Choose a new folder when changing the physics or mesh.

The default follows the moving equilibrium over its available window with adaptive stepping. It enables 1D transport with `c_pinch = -1.0`. The interferometer trace is sampled on the moving equilibrium timestamps and enables puff feedback with `target_variable = 1`, `Kp = 100`, and `Kd = 12`. The selected IMAS gas trace seeds the initial puff. The core-volume-averaged IMAS effective charge drives the run when available. Choose `zeff_source = 'constant'` for fixed effective charge or `'external'` for a native trace. Choose a new run directory after changing inputs. The local controls stop a run and resume from its latest accepted solution in the same folder.

When staging or restarting from an older parameter file, the writers remove the retired testcase-specific source settings and the obsolete Ohmic coefficient. A legacy standalone diffusion import is migrated to prescribed transport with additive profiles over all regions (`profile_operation = 'add'`, `transport_region_policy = 'legacy_all_regions'`). A deck combining the legacy import with a calculated transport model requires manual review before staging. The original source profile file is preserved.

The cold-start deck uses `epn = 2.5` and the mean-free-path correction on closed field lines. On open field lines, the free-streaming heat flux fractions are 0.6 for ions and 0.3 for electrons. Both conductivity ceilings are set to 150 keV, above the temperatures of interest in the example. The neutral flux uses the lagged limiter with the local ion temperature. The current solver derives the Ohmic coefficient from its normalization and Zeff.

The script-based input preparation also supports a solver transport namelist using `transport_model='prescribed'` and `profile_path`. Pass the namelist path to `prepare_cold_start_inputs` or `stage_transient_run` to resolve its relative profile path alongside the source namelist. For an edited namelist object, supply an absolute profile path. Staging copies the profile and updates the relative path in the run directory.

Replay writes `summary`, `equilibrium`, and `plasma_profiles` with `DBEntry.put()` and reads them with `DBEntry.get()`. The default is netCDF. The rectangular export contains densities, temperatures, parallel ion velocity, poloidal flux and the magnetic field, plus toroidal current density when available. Run metadata come from the first exported solution. The gas injection and spatially constant effective charge arrays contain the values from each exported time. Keep the native HDG files for restart.

To write through the IMAS Access Layer, set `export_uri` in the replay cell or set `HDG_IMAS_EXPORT_URI`, for example to `imas:hdf5?path=/path/to/new_entry` with `imas-core` installed. The notebook creates the entry at that URI. To read an existing entry, set `export = False` in the same cell.

To publish while HDG runs, set `live_imas_uri` in the last cold-start cell or set `HDG_IMAS_LIVE_URI`, for example to `imas:hdf5?path=/path/to/new_entry` with `imas-core` installed. Run the cell to follow the native outputs in the background. **Publish to IMAS** pauses or resumes the publisher independently of the solver. Keep the notebook kernel running. After reopening it, use the same run folder, URI and occurrence to catch up.

Use one publisher per entry and occurrence. It appends `summary`, `equilibrium`, and `plasma_profiles` on a fixed R–Z grid, closes the entry after each solution, and shows the latest time a reader can request with `get_slice()`. This path records the puff from each solution and can finish a time interrupted between IDS writes. Live and replay exports also write a static `wall` IDS with the tagged boundary, the earliest available native HDG mesh and the original startup files when available.

## Choose a wall and boundary spans

The supplied entry includes the tagged computational wall, an untagged reference wall and an untagged version of the computational wall. With `mesh_source = 'wall'`, use the plot toolbar to zoom or pan. Then turn the toolbar tool off, choose **Add puff** or **Add pump**, and click two outline vertices. The editor tags the shorter arc. For an open outline, confirm the dashed closing segment before staging. Density feedback requires a puff span.

After the first solution, the **Save the computational wall and mesh to IMAS** cell can add a wall occurrence to the input entry or write to a supplied output URI or netCDF file. The wall outline uses the standard limiter units. The solver-specific mesh archive and startup geometry/mesh files are stored in the wall IDS's code parameters. The `load_wall_mesh`, `native_wall_mesh` and `restore_wall_inputs` helpers read the archive and recover those inputs. Selecting this wall on a subsequent cold start restores the geometry automatically. Set `reuse_saved_geometry = False` to edit the outline.

When opening an existing run folder, the monitor uses its staged equilibrium, controls and saved wall. You can demonstrate the wall picker with another occurrence and then continue the original simulation. Use a new run directory to change the physics, wall or polynomial degree.

The mesh preview reads the actual Gmsh tags and highlights pump in blue and puff in orange. Set `show_mesh_preview = False` to skip the figure. For an edited wall, the notebook normally calls Gmsh to generate the startup mesh and stages it together with the geometry for later adaptation. With a build that supports native `.geo` startup, set `mesh_in_solver = True` to stage the geometry and let HDG create the startup mesh. The `solver_environment` script serves both the external Gmsh command and the solver. Gmsh is taken from `GMSH_EXECUTABLE`, `MHDG_GMSH_DIR/bin/gmsh`, or the configured PATH, unless you explicitly set `gmsh_executable`. A supplied `.msh` can be previewed directly.

For notebook-generated geometries, `wall_mesh_size_m` sets the target at wall points and `wall_mesh_max_size_m` limits Gmsh's characteristic size throughout the domain. Both default to 15 cm. Inspect the longest corner edge in the preview when changing the size or switching walls. HDG applies the selected polynomial order at startup.

The notebook can also use a supplied tagged `mesh.msh`, start from a tagged `geometry.geo`, or read an external two-column R–Z outline. With only a rectangular equilibrium, the notebook can generate a rectangular test domain. A native equilibrium HDF5 and separate control schedules can also be supplied. The [input readers and writers](../../hdg_postprocess/imas/input.py) define those formats.

For a sampled wall, `wall_curve_tolerance_m` defaults to 3 mm. The fitter combines nearly straight spans into lines and uses cubic Bézier splines on bends. Set the tolerance to `None` to keep every sample as a geometry vertex. Set `wall_corner_radius_m` to round sharp corners with tangent circular arcs. The radius is reduced where the neighbouring segments are short. Curve fitting keeps the pump and puff endpoints, and rounding applies only between ordinary wall spans. Review the mesh preview after changing the geometry settings. The [geometry writer](../../hdg_postprocess/imas/wall.py) also accepts separate interior contours for obstacles.

The second `core_profiles` occurrence is a comparison-only reconstruction. Its normalized toroidal-flux coordinate was filled from the matching equilibrium, interpolated in time and poloidal-flux radius. The supplied density and temperature values are retained where that mapping has radial coverage.

## Use the same functions in a Python script

The notebook selects input occurrences and exposes the physical controls. The following example stages a one-millisecond run using the supplied settings, including the IMAS density target, initial gas rate and effective charge.

The workflow modules are grouped under `hdg_postprocess.imas`:

- `catalog` discovers and reads IMAS inputs.
- `input` prepares controls and solver decks.
- `wall` and `wall_curves` construct tagged geometries.
- `local` stages and controls local runs and live export.
- `dashboard` displays input previews and solution histories.

The established rectangular export and reader API is available under `hdg_postprocess.imas_export`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from hdg_postprocess.imas.catalog import inspect_imas_entries, read_imas_summary, read_imas_zeff
from hdg_postprocess.imas.input import (
    configure_cold_start_deck, initial_control_value, load_imas_density_target,
    load_run_equilibrium, prepare_cold_start_inputs, stage_transient_run,
)

data = Path("demos/data/imas").resolve()
inventory = inspect_imas_entries([dict(uri=str(data / "imas_demo.nc"), run=0, label="Demo")])
equilibrium_entry = next(item for item in inventory if item.ids == "equilibrium")
density_entry = next(item for item in inventory if item.ids == "interferometer")
gas_entry = next(item for item in inventory if item.ids == "summary" and "Puff" in item.available)
zeff_entry = next(item for item in inventory if item.ids == "core_profiles" and "Zeff" in item.available)

equilibrium, window = load_run_equilibrium(imas_entry=equilibrium_entry, duration_s=0.001)
target = load_imas_density_target(density_entry.uri, time=equilibrium.time,
                                  channel=density_entry.available[0], **density_entry.options)
puff = initial_control_value(read_imas_summary(gas_entry)["Puff"], window[0], label="Gas trace")
zeff = read_imas_zeff(zeff_entry, window)

with TemporaryDirectory() as work:
    assets, traces = prepare_cold_start_inputs(
        work, equilibrium, window, target=target, puff=puff, zeff=zeff,
        transport_model=data / "transport_model.nml", geometry=data / "geometry.geo",
    )
    deck = configure_cold_start_deck(data / "param.txt", assets, traces)
    run = stage_transient_run(
        Path("demos/runs/imas-script"), equilibrium, mesh=data / "mesh.msh",
        param_template=deck, input_files=assets, window=window,
    )
```

Use `write_run_launcher(run, solver_path, mpi_ranks=4, omp_threads=3, environment=solver_environment)` from `hdg_postprocess.imas.input` to generate the launch script with your executable and environment. After HDG saves a solution, use `load_solution(path).plot.physical_overview()` for native plotting. The [IMAS export tutorial](../../docs/tutorials/imas_export.md) covers rectangular export from Python. To publish the tagged startup mesh alongside exported fields, use `put_run_wall(entry, run, occurrence=0)` from `hdg_postprocess.imas_export` with the open output DBEntry.

## Release check

From a clean checkout, install the demo dependencies and use the matching SolEdge-HDG build. Populate `demos/data/imas/` with the files in the table above. Exercise cold start through a saved timestep, then replay and check the rectangular IMAS readback. The supplied replay data also exercise the Python-only path.
