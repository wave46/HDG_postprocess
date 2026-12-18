# HDG_postprocess

A package to read and postprocess SOLEDGE-HDG solutions.

The library is used to postprocess conservative, adimensional SOLEDGE-HDG output into
physical plasma quantities on high-order unstructured meshes. Supported workflows include
loading legacy and newer solution layouts, recombining partitioned meshes and solutions,
sampling with HDG-aware interpolators, and evaluating wall and power-balance diagnostics.

## Supported solution layouts

The current loader supports the combinations exercised by the demo datasets:

- Legacy partitioned solution files with an external mesh.
- Legacy single-file solution files with an external mesh.
- Newer grouped single-file solutions with an embedded mesh.
- Models with `n`, `Gamma`, `Ti`, `Te`, neutrals, and optional `k`.

These scenarios are locked down by baseline regression tests under [tests/baselines](tests/baselines).

## Compatibility status

The refactor is intentionally staged.

- Legacy loaders and compatibility paths remain supported for the workflows still covered by the regression suite and maintained demos.
- The modern API now returns the structured `HDGsolution` object directly.
- Numerical behavior is protected by regression baselines for loading, mesh recombination, physical variables, interpolated samples, sampled profiles, power balance, and boundary summaries.

The demo compatibility contract is recorded in [compatibility_contract.md](docs/refactor/compatibility_contract.md).

## Tutorials

For a lighter entry point than the full demo notebooks, start with:

- [Installation](docs/tutorials/installation.md)
- [Solution Quickstart](docs/tutorials/solution_quickstart.md)
- [Mesh Quickstart](docs/tutorials/mesh_quickstart.md)
- [Migrating Solution API](docs/tutorials/migrating_solution_api.md)
- [Migrating Mesh API](docs/tutorials/migrating_mesh_api.md)
- [Point Sampling](docs/tutorials/point_sampling.md)
- [Power Balance](docs/tutorials/power_balance.md)
- [Boundary Summary](docs/tutorials/boundary_summary.md)
- [Setup Helpers](docs/tutorials/setup_helpers.md)
- [IMAS to HDG Cold Start](demos/imas/imas_cold_start.ipynb)
- [Replay HDG Solutions with IMAS](demos/imas/imas_replay.ipynb)
- [IMAS Demo Data and Installation](demos/imas/README.md)
- [IMAS Export](docs/tutorials/imas_export.md)

For canonical modern runnable examples, start with [demos/modern_api](demos/modern_api).

The longer legacy-compatible runnable examples remain in [demos/compatibility](demos/compatibility).

The historical demo solutions in the modern and compatibility notebooks were generated using earlier versions of SolEdge-HDG. Their original simulation settings are outdated. They are retained for physics interpretation and compatibility testing. See the [IMAS cold-start demo](demos/imas/imas_cold_start.ipynb) and current solver documentation for new simulations.

## Quick installation

For a fresh local environment, the simplest tested path is:

```bash
micromamba create -n hdg-postprocess-py312 -c conda-forge python=3.12 pip numpy scipy matplotlib cython silx pytest
micromamba activate hdg-postprocess-py312
pip install -e .
```

Then run a quick check:

```bash
python -m pytest tests/test_modern_api.py tests/test_mesh_ops.py -q
```

For the fuller local installation flow, see [Installation](docs/tutorials/installation.md).

## Setup data

Demos use the separately supplied `demos/data/` directory. Keep its subdirectories when unpacking the data.

| Directory | Contents |
| --- | --- |
| `imas/` | IMAS inputs, solver namelists, saved replay solutions and scalar traces, and the IMAS reader examples. See the [IMAS demo guide](demos/imas/README.md). |
| `solutions/` | The circular initialization and diffusion-continuation cases, detached plasma, three power-balance cases, and `transport_profiles.h5` and `transport_1d.h5`. |
| `meshes/`, `reference_elements/` | External mesh partitions and reference elements for legacy solutions and the mesh demo. New solver solutions carry their own reference element. |
| `atomic/`, `pics/` | Atomic coefficients for the legacy power and boundary examples, and the mesh demo illustration. See [Setup Helpers](docs/tutorials/setup_helpers.md). |
| `regression/` | Additional partitioned, embedded turbulence-model and neutral-wall solutions for the regression suite. |
| `test_fixtures.json` | Paths to the optional regression fixtures, relative to `demos/data/`. |

Generated IMAS runs and exports go under `demos/runs/`.

For the full regression suite, unpack the entire data directory, including `regression/`. The public notebooks use the other subdirectories. See the [baseline manifest](tests/baseline_manifest.json) for the test scenarios.

## Modern additive API

The legacy API remains supported:

```python
from hdg_postprocess.formats import load_from_file

solution = load_from_file.load_HDG_solution_from_file(...)
```

A modern convenience loader is also available for new code:

```python
from hdg_postprocess.api import load_solution

solution = load_solution(...)
full_cons = solution.fields.conservative(view="full")
simple_phys = solution.fields.physical(view="simple")
simple_psi = solution.equilibrium.poloidal_flux(view="simple")
profile = solution.sample.line(r_line, z_line, ["n", "te", "ti"])
power = solution.analysis.power_balance()
```

For direct data access, prefer the structured container API instead of the long legacy split-property names:

```python
simple_phys = solution.views.simple.solution.physical
simple_eq = solution.views.simple.equilibrium
glob_cons = solution.views.glob.solution.conservative
gauss_grad = solution.views.gauss.gradient.conservative
boundary_profile = solution.summary.boundary.profile
```

The preferred user-facing shape is the structured `views` / `summary` access pattern together with the grouped facades on `HDGsolution`.

For pointwise sampling, the API is now also grouped semantically:

```python
n = solution.pointwise.plasma.n(r, z)
grad_ti = solution.pointwise.gradients.ti(r, z, "x")
btor = solution.pointwise.fields.magnetic_field(r, z, "theta")
q_loss = solution.pointwise.sources.Q_loss_total(r, z)
```

## Legacy API

Existing notebooks and scripts can continue using the long-lived loader entrypoints:

```python
from hdg_postprocess.formats import load_from_file

mesh = load_from_file.load_HDG_mesh_from_file(...)
solution = load_from_file.load_HDG_solution_from_file(...)
```

This remains the compatibility baseline during the refactor.

Examples of compatibility-only legacy access that new code should avoid:

```python
solution.views.boundary_gauss.gradient.conservative
```

These aliases are still kept for demo and notebook compatibility, but new code should use the structured container API instead.

## Dependencies

Current practical runtime dependencies include:

- `numpy`
- `scipy`
- `matplotlib`
- `silx` for HDF5 dictionary loading in the current file readers

`raysect` is no longer required for the production interpolation path. It is still useful as an optional comparison baseline in the locator benchmark tooling, and the transition history is documented in [locator_decision.md](docs/refactor/locator_decision.md).

## Python support

The current validated environments are:

| Python | Full `pytest tests -q` | Notes |
|---|---:|---|
| 3.8 | passed | legacy working environment |
| 3.10 | passed | good fresh-environment target |
| 3.11 | passed | slightly faster than 3.8/3.10 |
| 3.12 | passed | fastest among the tested versions |
| 3.13 | passed | works, with no extra code changes beyond the compatibility fixes already in this branch |

The package metadata still declares `requires-python = ">=3.8"`. For fresh installations, Python `3.11` or `3.12` is currently the most practical choice.

## Refactor status

The current branch has completed the safety-foundation phase:

- regression baselines generated from demo datasets
- automated regression tests for legacy and newer formats
- internal I/O normalization layer
- partial split of mesh and solution internals
- structured public API on `HDGsolution`

The most disruptive public-API cleanup is already done:

- grouped facades are the preferred public API
- structured containers are the preferred state surface
- the old flat wrapper layer has been removed

The main remaining refactor targets are:

- broader user documentation and tutor-style examples
- final polish of internal helper layers where needed

Parallel heat transport reads saved solver settings for boundary, pointwise and
Gauss diagnostics. See [the heat-flux API and model conventions](docs/tutorials/parallel_heat_flux.md).
