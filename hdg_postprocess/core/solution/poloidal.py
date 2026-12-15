from numbers import Integral

import numpy as np

from hdg_postprocess.core.solution.preparation import project_full_to_simple
from hdg_postprocess.routines.plasma import (
    calculate_n_cons,
    calculate_Te_cons,
    calculate_Ti_cons,
    calculate_u_cons,
)


def poloidal_physical_fields(solution, plane):
    """Project a toroidal trace or angle average of physical fields onto the R–Z mesh."""
    if solution.n_partitions != 1:
        raise NotImplementedError("3D poloidal plots require a single checkpoint with the assembled mesh.")

    mesh = solution.mesh
    numerics = solution.parameters.get("numerics", {})
    n_toroidal = int(np.asarray(numerics.get("Number_of_elements_in_the_toroidal_direction", 0)).item())
    degree = int(np.asarray(numerics.get("Polynomial_degree_in_the_toroidal_direction", 0)).item())
    angles = np.asarray(mesh.mesh_parameters.get("toroidal_angles", ()), dtype=float)
    if (
        n_toroidal < 1
        or degree < 1
        or angles.shape != (n_toroidal * degree + 1,)
        or not np.isfinite(angles).all()
        or np.any(np.diff(angles) <= 0)
    ):
        raise ValueError("The checkpoint must contain a complete, increasing toroidal grid.")

    n_elements, n_nodes = mesh.global_state.connectivity.shape
    shape = (n_toroidal, n_elements, degree + 1, n_nodes, solution.neq)
    raw = solution.raw.solutions[0]
    if raw.size != np.prod(shape):
        raise ValueError(f"3D state size {raw.size} does not match the saved mesh and toroidal grid {shape}.")
    conservative = raw.reshape(shape)

    angle = None
    if plane is not None:
        if not isinstance(plane, Integral) or not 0 <= plane < angles.size:
            raise ValueError(f"plane must be an integer between 0 and {angles.size - 1}.")
        # At a shared plane use the element on the increasing-angle side, except at the upper end.
        element = min(plane // degree, n_toroidal - 1)
        conservative = conservative[element, :, plane - element * degree]
        angle = angles[plane]

    states = conservative.reshape(-1, solution.neq)
    indices = solution.metadata.indices.conservative
    scales = solution.parameters["adimensionalization"]
    fields = {
        r"Density [m$^{-3}$]": calculate_n_cons(states, scales["density_scale"], indices),
        "Parallel velocity [m/s]": calculate_u_cons(states, scales["speed_scale"], indices),
    }
    if b"nEi" in indices and b"nEe" in indices:
        temperature_scale = scales["temperature_scale"]
        mref = solution.parameters["physics"]["Mref"]
        fields["Ion temperature [eV]"] = calculate_Ti_cons(states, temperature_scale, mref, indices)
        fields["Electron temperature [eV]"] = calculate_Te_cons(states, temperature_scale, mref, indices)

    physical = np.column_stack(tuple(fields.values())).reshape(*conservative.shape[:-1], len(fields))
    if plane is None:
        # Integrate each element's own traces using the saved angular spacing.
        element_nodes = np.arange(n_toroidal)[:, None] * degree + np.arange(degree + 1)
        widths = np.diff(angles[element_nodes], axis=1)
        adjacent_means = 0.5 * (physical[:, :, :-1] + physical[:, :, 1:])
        physical = np.einsum("tj,tejnp->enp", widths, adjacent_means) / (angles[-1] - angles[0])

    return project_full_to_simple(solution, physical), tuple(fields), angle
