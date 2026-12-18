# Solution Quickstart

This quickstart shows the preferred modern way to load and inspect an `HDGsolution`.

## Load a solution

For a single solution file with an embedded mesh, pass its path.

```python
from hdg_postprocess.api import load_solution

solution = load_solution("solution.h5")
```

The reader automatically uses reference-element tables saved in the solution for
Gauss-point analysis and interpolation. It builds the plotting and sampling
triangulation from the saved poloidal reference nodes. For older solutions that
require a reference element, pass the matching `.mat` file to
`configure_solution_setup(solution, reference_element=...)` before running the
analysis. The same setup call can explicitly select a different reference element.

The directory-and-basename form also accepts external meshes and partitioned saves.

```python
from hdg_postprocess.api import load_solution

solution = load_solution(
    solution_path,
    solution_base,
    mesh_path,
    mesh_base,
    n_partitions,
)
```

Legacy loaders still work, but the structured API below is the recommended surface for new analysis code.

## Inspect the main containers

State is grouped into a few predictable places:

```python
solution.views
solution.summary
solution.metadata
solution.additional_parameters
solution.raw
```

Typical examples:

```python
full_cons = solution.views.glob.solution.conservative
simple_phys = solution.views.simple.solution.physical
simple_eq = solution.views.simple.equilibrium
boundary_profile = solution.summary.boundary.profile
flags = solution.metadata.flags
```

These examples show the main roles of the containers:
- `views.glob.solution.conservative` is the assembled full-mesh conservative solution.
- `views.simple.solution.physical` is the reduced simple-mesh physical view that is often easiest to inspect.
- `views.simple.equilibrium` stores the cached simple-view equilibrium arrays such as magnetic field, poloidal flux, and `jtor`.
- `summary.boundary.profile` stores the last computed boundary-summary table.
- `metadata.flags` tells you which assembled and derived states are already available.

## Use grouped facades for behavior

The main grouped facades are:

- `solution.fields`
- `solution.analysis`
- `solution.sample`
- `solution.plot`
- `solution.assembly`
- `solution.equilibrium`
- `solution.sources`
- `solution.neutrals`
- `solution.turbulence`
- `solution.pointwise`

Examples:

```python
full_cons = solution.fields.conservative(view="full")
simple_phys = solution.fields.physical(view="simple")
simple_psi = solution.equilibrium.poloidal_flux(view="simple")
power = solution.analysis.power_balance()
profile = solution.sample.line(r_line, z_line, ["n", "te", "ti"])
```

`solution.fields.*` returns assembled plasma arrays, `solution.equilibrium.*` exposes cached equilibrium views and derived equilibrium helpers, `analysis.power_balance()` evaluates the integrated source and sink terms, and `sample.line(...)` interpolates the requested variables along an arbitrary curve without exposing the low-level interpolator machinery.

Use `solution.analysis.saved_balance()` to read the solver's recorded diagnostics.
The [power-balance guide](power_balance.md) shows how to use both balance methods.

## Poloidal plots from 3D checkpoints

Load a combined solver checkpoint with its embedded mesh and use the same plotting entry point as in 2D.

```python
solution = load_solution(solution_path, solution_base)
fig, axes, fields = solution.plot.physical_overview()
slice_fig, slice_axes, slice_fields = solution.plot.physical_overview(plane=0)
mesh_ax = solution.mesh.plot.full()
```

By default the plot shows the angle-weighted mean over the saved toroidal sector.
It converts the saved states to physical fields first, then integrates between
adjacent nodes of each toroidal element with the trapezoidal rule. `plane` selects
a zero-based saved angle. At a shared plane the slice uses the trace from the
element on the increasing-angle side. The final plane uses the last element's
upper trace.

The returned array has one row per poloidal mesh vertex and columns for density,
parallel velocity, and, for thermal checkpoints, ion and electron temperature.
Plot limits are in the displayed physical units. The plots use the embedded
poloidal mesh and work without an external reference-element file.

## Transport coefficients

```python
# Effective perpendicular diffusion and radial pinch, in physical units.
main = solution.transport_1d.coefficient_profiles()
pfr = solution.transport_1d.coefficient_profiles(rho=[0.94, 0.95, 0.99], region="private_flux")
fields = solution.transport_1d.coefficient_profiles(view="simple")
raw = solution.transport_1d.coefficient_profiles(effective=False, dimensional=False)
```

For 1D output, omission of `rho` uses the saved `rho_grid`. `region="main"`
(default) follows the core through rho=1 and main SOL above it; explicit branches
are `core`, `main_sol`, and `private_flux`. Choose rho values on the intended
branch. Custom rho values resolve narrow bands independently of the saved grid.
The same arguments are available on `effective_profiles()` and `profile(name)`.

Effective coefficients follow solver order: parameter-file and imported
background, modeled interpolation/floors/blending under its topology policy,
then the prescribed band and far-SOL/PFR minimum. Saved `band_rho`, `far_sol_rho`
and `far_sol_pfr_rho` resolve OMP inputs without recomputing the equilibrium map.
For `transport_model='prescribed'`, the saved table is interpolated with clamped
endpoints, including the magnetic axis. `profile_operation='add'` adds it to the
background, while `'replace'` sets the coefficient directly in the selected regions.
The band and far-SOL/PFR minimum are applied afterwards.
The scalar pinch includes its window, region policy and whether any equations
receive it; `params.pinch_equations` identifies those equations. Diffusion is the
perpendicular coefficient; isotropic additions and numerical stabilization are
separate. Unit conversion is applied last.

Mesh views (`simple`, `full`, `gauss`) choose regions from local geometry;
explicit `rho`/`region` arguments are for 1D output only. Nodal views prefer the
solver's saved rho and region labels. Gauss views reconstruct rho from the
interpolated normalized flux and classify coordinates against the saved LCFS
contour; integer region labels are never interpolated. This is a reconstruction,
not the solver's direct equilibrium evaluation at Gauss points. Older files
without topology retain unshaped legacy-policy behavior; restricted policies or
shapes require saved labels or the LCFS contour.

### Plot transport profiles and maps

```python
fig, axes, profiles = solution.plot.transport_profiles(label="final")
initial_solution.plot.transport_profiles(axes=axes, label="initial", ls="--")

fig, axes, fields = solution.plot.transport_2d()

# Select panels, units, raw/effective coefficients, or a radial branch.
solution.plot.transport_profiles(coefficients=["d_fs", "chi_i_fs"],
                                 region="private_flux", rho=[0.94, 0.95, 0.99])
solution.plot.transport_2d(coefficients="d_fs", effective=False, dimensional=False,
                           log=False, limits={"d_fs": (0.0, None)})
```

Both methods return `(fig, axes, data)` without calling `show()`. Defaults plot
all available coefficients in physical units with the effective evaluator above:
logarithmic diffusion and linear signed pinch, automatic labels and hidden spare
panels. `coefficients` accepts one name or a sequence. `axes` accepts existing
Matplotlib axes; `label` adds legends for 1D overlays. Additional 1D keyword
arguments are passed to `Axes.plot` (for example `lw=2` or `ls="--"`).

For effective 1D plots, the automatic rho grid includes the saved raw-profile
samples, a dense background grid, band/ramp samples and the main-SOL extent from
saved nodal rho when available. This resolves narrow features without changing
the saved data. Pass `rho` to choose the sampling explicitly; raw 1D plots use
the saved grid by default. `region` follows the branch convention above.

The 2D method evaluates the simple nodal view with local topology and uses the
existing mesh renderer. `n_levels` controls contours and `cmap` overrides the
colormap. Colorbar ticks use readable values independently of contour levels.
Pinch uses a signed colormap with a symmetric default range. `limits`
maps coefficient names to bounds in the displayed units, also for log plots;
`None` endpoints autoscale. No fixed diffusion floor is imposed for display.
Nonpositive values (and triangles containing them) are omitted on log plots;
all-zero fields use linear scale. Use `log=False` to display zero diffusion.
Returned coefficient data are unaffected by display masking.

## Pointwise access

Pointwise access is grouped semantically:

```python
n = solution.pointwise.plasma.n(r, z)
ti = solution.pointwise.plasma.ti(r, z)
grad_ti = solution.pointwise.gradients.ti(r, z, "x")
btor = solution.pointwise.fields.magnetic_field(r, z, "theta")
q_loss = solution.pointwise.sources.Q_loss_total(r, z)
```

These pointwise calls are intended for local diagnostics: plasma accessors return local state variables, gradient accessors project a requested derivative component, field accessors expose magnetic-equilibrium quantities, and source accessors evaluate local source or loss terms.

## Common workflows

### Sample a line

```python
solution.sample.define_interpolators()
line = solution.sample.line(r_line, z_line, ["n", "te", "ti", "M"])
```

Calling `define_interpolators()` once prepares the reusable interpolation cache; the following `line(...)` call then reuses that setup to evaluate several variables efficiently at the same coordinates.

### Compute power balance

Power balance usually needs atomic and neutral settings first, just as in the legacy workflow:

```python
from hdg_postprocess.api import configure_solution_setup

configure_solution_setup(
    solution,
    reference_element=reference_element_path,
    radiation_model="nitrogen_cooling",
    atomic_data_dir="path/to/atomic",
    neutral_diffusion=True,
)
power = solution.analysis.power_balance()
wall = solution.analysis.boundary_summary()
```

The helper loads the reference element and common atomic / neutral-diffusion presets in one place. The atomic data directory stays explicit, so demo-local data paths are not silently baked into the library API.

### Access Gauss and boundary views

```python
gauss_cons = solution.fields.conservative(view="gauss")
boundary_cons = solution.fields.conservative(view="boundary")
boundary_gauss_cons = solution.fields.conservative(view="boundary_gauss")
gauss_psi = solution.equilibrium.poloidal_flux(view="gauss")
```

These views expose the same state on different discretization layouts: volume quadrature points, ordered boundary faces, and boundary quadrature points.

## Next reading

- [Mesh Quickstart](mesh_quickstart.md)
- [Point Sampling](point_sampling.md)
- [Power Balance](power_balance.md)
- [Boundary Summary](boundary_summary.md)
- [Setup Helpers](setup_helpers.md)
- [Migrating Solution API](migrating_solution_api.md)
- [migration_notes.md](../refactor/migration_notes.md)
- modern demo notebook [01_solution_basics.ipynb](../../demos/modern_api/01_solution_basics.ipynb)
- compatibility demos in [demos/compatibility](../../demos/compatibility)
