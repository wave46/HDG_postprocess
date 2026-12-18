# Power Balance

## Read the solver's saved balance

```python
from hdg_postprocess.api import load_solution

solution = load_solution("solution.h5")
saved = solution.analysis.saved_balance()
```

The saved report is available for single solution files written with balance
diagnostics enabled. Its keys follow the file's `summary` or `equations` group.
Some older files supply a `balance` group. If the file contains no balance report,
the method returns `None`. Reported signs and units follow the solver, and 3D
totals cover the modeled toroidal sector. The `physical_boundary_complete` flag,
when present, indicates whether every physical boundary type was covered.

For a thermal solution written with `balance_diagnostics_mode = 'detailed'`,
the electron radiation term is a signed loss in watts.

```python
electron = saved["equations"]["nEe"]
radiated_power = -electron["physical"]["volume_components"]["radiation"]
```

## Recalculate from the written fields

```python
power = solution.analysis.power_balance()
power["total_heating"]
power["total_loss"]
power["total_wall_loss"]
power["power_balance"]
```

The recalculation integrates sources and wall losses from the written 2D fields.
Reconstructed Ohmic heating uses the current solver's smooth suppression for
electron temperatures from 0.1 to 1 eV, with zero heating at or below 0.1 eV.
This applies the current source model when recalculating a historical solution too.
For solutions with prescribed Gaussian heating, `gaussian_heating_i`,
`gaussian_heating_e` and `gaussian_heating` give the deposited powers in watts.
They use the saved source positions, widths and nominal full-torus powers, with
the solver's three-width cutoff and analytical normalization. Only the part
inside the mesh contributes. Gaussian heating and file-based `external_heating`
are included independently in `total_heating`.

The solver's saved report comes from the previous Newton iterate, so a solution
written before convergence can give different values. The reader uses embedded
reference tables and atomic fits when available. For older solutions or to apply
explicit analysis overrides, see [Setup Helpers](setup_helpers.md).

## Related docs

- [Solution Quickstart](solution_quickstart.md)
- [Point Sampling](point_sampling.md)
- [Boundary Summary](boundary_summary.md)
- compatibility demo notebook [hdg_solution_power_balance.ipynb](../../demos/compatibility/hdg_solution_power_balance.ipynb)
