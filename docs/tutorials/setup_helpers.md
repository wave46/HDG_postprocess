# Setup Helpers

Some workflows need a bit more than just loading a mesh or solution. This guide collects the small helper utilities used to attach reference elements and configure atomic, neutral-diffusion, and turbulence parameter bundles.

## What these helpers are for

The main public setup helpers are:

- `load_reference_element(path)`
- `make_atomic_parameters(radiation_model, data_dir=...)`
- `make_neutral_diffusion_parameters()`
- `make_turbulence_parameters()`
- `configure_solution_setup(...)`

They exist to keep notebooks and scripts from repeating long `.mat` and `.npy` loading blocks.

## When you need them

You typically need a reference element for:

- Gauss-volume assembly
- boundary-Gauss assembly
- interpolator construction
- point and line sampling

You typically need atomic data for:

- power-balance workflows
- ionization / recombination / charge-exchange source terms
- optional cooling-factor calculations

You typically need neutral-diffusion and turbulence parameters for:

- neutral transport-derived quantities such as `dnn` and `mfp`
- turbulence-derived quantities such as `dk`

## Expected local layout

The demos can load external data from this layout under the repository root:

```text
demos/data/
  solutions/
    transport_profiles.h5
    transport_1d.h5
  reference_elements/
    reference_triangle_P4.mat
    reference_triangle_P8.mat
  atomic/
    alpha_iz.npy
    alpha_rec_2.1.8JH.npy
    alpha_energy_iz.npy
    alpha_energy_rec.npy
    LZ_Nitrogen_adas_fit_te_2e-1_4e3.npy
    LZ_Tungsten_adas_fit_te_2e0_4e4.npy
```

The transport notebooks use these checkpoint filenames by default. To use your own files, set the checkpoint and its matching reference element in the notebook's setup cell.

## Reference element only

```python
from hdg_postprocess.api import load_reference_element

solution.mesh.metadata.reference_element = load_reference_element(
    "demos/data/reference_elements/reference_triangle_P8.mat"
)
```

This is the minimum setup for interpolator construction and sampling workflows.

## Build parameter bundles explicitly

```python
from hdg_postprocess.api import (
    make_atomic_parameters,
    make_neutral_diffusion_parameters,
    make_turbulence_parameters,
)

atomic = make_atomic_parameters("nitrogen_cooling", data_dir="demos/data/atomic")
dnn = make_neutral_diffusion_parameters()
dk = make_turbulence_parameters()
```

Use these lower-level helpers when you want to keep setup steps explicit in a script or override one of the returned dictionaries before attaching it to a solution.

## Configure a solution in one step

```python
from hdg_postprocess.api import configure_solution_setup

configure_solution_setup(
    solution,
    reference_element="demos/data/reference_elements/reference_triangle_P8.mat",
    radiation_model="nitrogen_cooling",
    atomic_data_dir="demos/data/atomic",
    neutral_diffusion=True,
    turbulence=False,
)
```

This helper:

- loads and attaches the reference element
- builds and attaches the requested atomic bundle
- fills and adimensionalizes the default neutral-diffusion bundle when requested
- fills and adimensionalizes the default turbulence bundle when requested

## Availability

These auxiliary files are available on request when you need to run the full demos, baseline regeneration, or benchmark workflows. The core package structure does not assume they are public repository contents.

## Saved physics settings

Ionization energy calculations use the solution's `ionization_ion_energy_fraction`.
For an older solution without this field, set
`solution.parameters["physics"]["ionization_ion_energy_fraction"]` to the known run
value before calculating sources or power balance. The legacy `R_E` key is also accepted.

Use `solution.neutrals.diffusion_floor()` to inspect the saved neutral diffusion
floor in solver-normalized units. When the solution records both diffusion
limits, neutral field and profile calculations use them automatically.
`configure_solution_setup(solution, neutral_diffusion=True)` also uses the saved
limits when available. Supply an explicit neutral-diffusion bundle for older
solutions or to choose different limits for analysis.

For a 2D solution with saved impurity fits, `solution.sources.impurity_radiation("gauss")`
evaluates the local radiated power density in W/m³. The last axis follows the order
of the saved impurity entries. For a legacy solution with only a single impurity
and no saved fit, use `configure_solution_setup(...)` with its known cooling model.

Solutions from the AMJUEL and expanded charge-exchange build also record the
hydrogen fits used for ionization, recombination, and charge exchange. The
postprocessor uses those fits when opening the solution, including for neutral
diffusion and wall diagnostics. Pass `radiation_model` and `atomic_data_dir` to
`configure_solution_setup(...)` to supply a bundle for an older solution or to
deliberately use different hydrogen rates in the analysis.

## Related docs

- [Solution Quickstart](solution_quickstart.md)
- [Point Sampling](point_sampling.md)
- [Power Balance](power_balance.md)
- [Boundary Summary](boundary_summary.md)
