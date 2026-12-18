# Parallel heat flux from saved transport settings

`sol.fields.heat_flux('full', species='e')` returns physical parallel electron heat
flux in W/m², signed along B. Views are `full`, `simple`, `gauss`, and
`boundary_gauss`; choose `species='i'` for ions. `component='conductive'` or
`'convective'` selects a component; the default is their sum. Boundary trace-state
evaluation uses `skeleton=True`, with the element gradient, as in the solver.
Raw boundary-Gauss views keep their native order; `analysis.boundary_summary`
reverses every returned field within each face, including the heat flux.

Boundary `q_*_par[_cond][_skeleton]`, point/line `q_*_par[_cond]`, and flux-surface
heat diagnostics now share this implementation. This changes these diagnostics
for files enabling saturation or saving a cap different from the former fixed
50 eV. Existing `routines.plasma` classical functions keep their explicit inputs.
For an explicit classical comparison at any supported view, use
`sol.fields.heat_flux(..., classical=True)`: it keeps the saved ceiling but
bypasses regional conductivity corrections and free-streaming saturation.
Convection is unchanged. Numerical stabilization is not a physical heat flux.

Both the existing ion/electron conservative functions and the saved-model path
use `routines.plasma.calculate_parallel_heat_conduction`, the single array kernel
for conductivity, its ceiling and saturation. It takes physical temperatures,
parallel gradients and explicit coefficients without accessing a solution or
mesh. The solution layer supplies geometry and saved parameters. The original
conservative-function signatures and classical defaults are unchanged.

The implementation follows MHDG's `NGammaTiTe/heat_fluxes` sources: classical
conductivity with saved `epn`, the selected closed-core `mean_free_path` or
`neoclassical` correction, then the saved `T_fluxlim_maxi/e` conductivity ceiling,
then optional free-streaming saturation **outside the closed core only**.
The ceilings are nondimensional temperatures; multiply by `temperature_scale`
to express them in eV. `testcase=2` bypasses the ceiling as in the solver.
The saturation switch is `flux_limiter`, with species fractions `c_fli/e`.
The solver's energy/free-streaming floors and SI mass constants are retained.
The saved `magnetic/lcfs_contour` defines the closed core; private flux is open.

For core corrections, `sol.equilibrium.core_heat_geometry()` returns the cached
`rho`, `length_m`, `epsilon`, and `source`. Current solution outputs do not save
the solver's circuit table. The library reconstructs its defining integrals
from native high-order psi contours and sampled B, with smooth-axis/logarithmic
X-point continuation. This is a geometry approximation, explicitly identified
by `source`; exact core reproduction requires the solver's original circuit
table. Core mode requires saved LCFS/axis geometry and normalized psi. The target
open-field calculation requires no circuit reconstruction.

Older files without the new model settings default to core mode off, exponent
2.5 and, only when the cap itself is absent, the previous 50 eV ceiling. When
LCFS geometry is absent with core mode off, enabled local saturation applies
everywhere, matching the older topology-free model. A requested core correction
with missing geometry raises an error instead of silently using another model.
