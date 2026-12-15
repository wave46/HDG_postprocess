from copy import deepcopy

import numpy as np
from silx.io.dictdump import h5todict

from .types import NormalizedMeshData, NormalizedSolutionData

NEUTRAL_WALL_SOURCE_KEYS = {
    "element_puff_total",
    "element_pump_total",
    "element_net_total",
    "puff_flux_density",
    "pump_flux_density",
    "net_flux_density",
}


def _build_partition_filename(path, name_base, n_partition, n_partitions):
    if n_partitions == 1:
        return f"{path}{name_base}.h5"
    return f"{path}{name_base}_{n_partition}_{n_partitions}.h5"


def _normalize_simulation_parameters(parameters):
    normalized = deepcopy(parameters)
    for key, item in normalized["adimensionalization"].items():
        if len(item) == 1:
            normalized["adimensionalization"][key] = item[0]
    physics = normalized["physics"]
    for key, item in physics.items():
        if key != "atomic" and isinstance(item, np.ndarray) and item.ndim and item.shape[0] == 1:
            physics[key] = item[0]

    for saved_name, field in (
        ("external_heating_ions", "external_heating_i"),
        ("external_heating_electrons", "external_heating_e"),
    ):
        if saved_name in physics:
            physics.setdefault(field, physics.pop(saved_name))
    return normalized


def detect_solution_format(solution_file):
    if "solution" in solution_file:
        return "grouped_solution"
    return "flat_solution"


def detect_mesh_format(mesh_file):
    if "mesh" in mesh_file:
        return "grouped_mesh"
    return "flat_mesh"


def _extract_solution_partition(solution_file, parameters):
    solution_group = solution_file["solution"] if detect_solution_format(solution_file) == "grouped_solution" else solution_file
    magnetic_group = solution_file["magnetic"] if "magnetic" in solution_file else solution_file
    boundary_group = solution_file["mesh"] if "mesh" in solution_file else solution_file

    equilibrium = {}
    if parameters["switches"]["ohmicsrc"][0] == 1:
        equilibrium["plasma_current"] = magnetic_group["Jtor"].T
    equilibrium["magnetic_field"] = magnetic_group["magnetic_field"].T
    if "magnetic_psi" in magnetic_group:
        equilibrium["poloidal_flux"] = magnetic_group["magnetic_psi"].T

    for key in ("rho_pol_norm", "topology_region"):
        if key in magnetic_group:
            equilibrium[key] = magnetic_group[key].T
    equilibrium["topology_ids"] = {
        name: magnetic_group["region_id_" + name]
        for name in ("core", "main_sol", "private_flux") if "region_id_" + name in magnetic_group
    }

    # Geometry saved by the solver; shared across partitions, no nodal reassembly.
    equilibrium["heat_geometry"] = {
        key: magnetic_group[key].T for key in ("lcfs_contour", "axis", "lcfs_source_id") if key in magnetic_group
    }

    solution_boundary_data = {}
    if "boundary_flags" in boundary_group:
        solution_boundary_data["boundary_flags"] = boundary_group["boundary_flags"].T
    elif "boundaryFlag" in boundary_group:
        solution_boundary_data["boundary_flags"] = boundary_group["boundaryFlag"].T

    if "exterior_faces" in boundary_group:
        solution_boundary_data["exterior_faces"] = boundary_group["exterior_faces"].T.astype(int) - 1
    elif "extfaces" in boundary_group:
        solution_boundary_data["exterior_faces"] = boundary_group["extfaces"].T.astype(int) - 1

    transport_1d = {}
    transport_group = None
    if "transport_1d" in solution_file:
        transport_group = solution_file["transport_1d"]
    elif isinstance(solution_group, dict) and "transport_1d" in solution_group:
        transport_group = solution_group["transport_1d"]
    if transport_group is not None:
        for key, value in transport_group.items():
            transport_1d[key] = value

    neutral_flux_limiter_diagnostics = _extract_neutral_flux_limiter_diagnostics(solution_file, parameters.get("physics", {}))

    neutral_wall_source_diagnostics = {}
    if _has_nested(solution_file, ("diagnostics", "balance", "neutrals", "particles", "nodal_wall_sources")):
        diagnostics_group = _nested(solution_file, ("diagnostics", "balance", "neutrals", "particles", "nodal_wall_sources"))
        for key, value in diagnostics_group.items():
            if key in NEUTRAL_WALL_SOURCE_KEYS:
                neutral_wall_source_diagnostics[key] = value
    elif "neutral_wall_sources_diagnostics" in solution_file:
        diagnostics_group = solution_file["neutral_wall_sources_diagnostics"]
        for key, value in diagnostics_group.items():
            if key in NEUTRAL_WALL_SOURCE_KEYS:
                neutral_wall_source_diagnostics[key] = value

    return {
        "raw_solution": solution_group["u"],
        "raw_solution_skeleton": solution_group["u_tilde"],
        "raw_gradient": solution_group["q"],
        "equilibrium": equilibrium,
        "boundary_info": solution_boundary_data,
        "transport_1d": transport_1d,
        "neutral_flux_limiter_diagnostics": neutral_flux_limiter_diagnostics,
        "neutral_wall_source_diagnostics": neutral_wall_source_diagnostics,
    }


def _extract_neutral_flux_limiter_diagnostics(solution_file, physics):
    fields_path = ("diagnostics", "neutral_flux_limiter", "fields")
    if not _has_nested(solution_file, fields_path):
        return dict(solution_file.get("neutral_flux_limiter_diagnostics", {}))

    fields = _nested(solution_file, fields_path)
    dnn = fields["dnn"]
    phi = fields["phi"]
    gamma_unlimited = fields["gamma_unlimited_norm"]
    gamma_cap = fields["gamma_cap"]
    diagnostics = {
        "Dnn": dnn,
        "phi": phi,
        "Gamma_unlim": gamma_unlimited,
        "Gamma_max": gamma_cap,
        "D_eff": phi * dnn,
        "Gamma_lim": phi * gamma_unlimited,
    }
    if "neutral_flux_limiter_eps" in physics:
        regularized_flux = np.hypot(gamma_unlimited, physics["neutral_flux_limiter_eps"])
        # Match the solver's finite sentinel for positive flux with a zero cap.
        zero_cap_ratio = np.where(regularized_flux > 0.0, np.finfo(regularized_flux.dtype).max, 0.0)
        diagnostics["activation_ratio"] = np.divide(
            regularized_flux, gamma_cap, out=zero_cap_ratio, where=gamma_cap > 0.0,
        )
    return diagnostics


def _has_nested(container, path):
    try:
        _nested(container, path)
    except KeyError:
        return False
    return True


def _nested(container, path):
    current = container
    for key in path:
        current = current[key]
    return current


def _saved_balance(solution_file, parameters):
    diagnostics = solution_file.get("diagnostics", {})
    report = {}
    for key in ("summary", "equations", "balance"):
        group = diagnostics.get(key)
        if isinstance(group, dict):
            data = _balance_values(group)
            if data:
                report[key] = data
    if not report:
        return None

    mode = parameters.get("switches", {}).get("balance_diagnostics_mode")
    if mode is not None:
        report["mode"] = _balance_scalar(mode)
    if "physical_boundary_complete" in diagnostics:
        report["physical_boundary_complete"] = bool(_balance_scalar(diagnostics["physical_boundary_complete"]))
    return report


def _balance_values(group):
    values = {}
    for key, value in group.items():
        if key == "nodal_wall_sources":
            continue  # These per-node fields already have their own reader.
        if isinstance(value, dict):
            nested = _balance_values(value)
            if nested:
                values[key] = nested
        else:
            values[key] = _balance_scalar(value)
    return values


def _balance_scalar(value):
    array = np.asarray(value)
    if array.size != 1:
        return value
    scalar = array.item()
    return scalar.decode().strip(" \x00") if isinstance(scalar, bytes) else scalar


def load_solution_data(solpath, solname_base, meshpath=None, meshname_base=None, n_partitions=1):
    raw_solutions = []
    raw_solutions_skeleton = []
    raw_gradients = []
    raw_equilibriums = []
    raw_solution_boundary_infos = []
    raw_transport_1d = []
    raw_neutral_flux_limiter_diagnostics = []
    raw_neutral_wall_source_diagnostics = []

    parameters = None
    saved_balance = None

    for n_partition in range(1, n_partitions + 1):
        solfile_name = _build_partition_filename(solpath, solname_base, n_partition, n_partitions)
        solution_file = h5todict(solfile_name)

        if n_partition == 1:
            parameters = _normalize_simulation_parameters(solution_file["simulation_parameters"])
            if n_partitions == 1:
                saved_balance = _saved_balance(solution_file, parameters)

        partition_data = _extract_solution_partition(solution_file, parameters)
        raw_solutions.append(partition_data["raw_solution"])
        raw_solutions_skeleton.append(partition_data["raw_solution_skeleton"])
        raw_gradients.append(partition_data["raw_gradient"])
        raw_equilibriums.append(partition_data["equilibrium"])
        raw_solution_boundary_infos.append(partition_data["boundary_info"])
        raw_transport_1d.append(partition_data["transport_1d"])
        raw_neutral_flux_limiter_diagnostics.append(partition_data["neutral_flux_limiter_diagnostics"])
        raw_neutral_wall_source_diagnostics.append(partition_data["neutral_wall_source_diagnostics"])

    if meshpath is None and meshname_base is None:
        meshpath = solpath
        meshname_base = solname_base
    elif meshpath is None or meshname_base is None:
        raise ValueError("If meshpath or meshname_base is given, both must be given")

    return NormalizedSolutionData(
        raw_solutions=raw_solutions,
        raw_solutions_skeleton=raw_solutions_skeleton,
        raw_gradients=raw_gradients,
        raw_equilibriums=raw_equilibriums,
        raw_solution_boundary_infos=raw_solution_boundary_infos,
        raw_transport_1d=raw_transport_1d,
        raw_neutral_flux_limiter_diagnostics=raw_neutral_flux_limiter_diagnostics,
        raw_neutral_wall_source_diagnostics=raw_neutral_wall_source_diagnostics,
        parameters=parameters,
        n_partitions=n_partitions,
        mesh_path=meshpath,
        mesh_name_base=meshname_base,
        saved_balance=saved_balance,
    )


def _extract_mesh_partition(mesh_file, n_partition, n_partitions):
    mesh_group = mesh_file["mesh"] if detect_mesh_format(mesh_file) == "grouped_mesh" else mesh_file

    mesh_partition = {
        "vertices": mesh_group["X"].T.copy(order="C"),
        "connectivity": mesh_group["T"].T.astype(int) - 1,
        "connectivity_boundary": mesh_group["Tb"].T.astype(int) - 1,
        "mesh_numbers": {
            "Nelems": int(mesh_group["Nelems"][0]),
            "Nextfaces": int(mesh_group["Nextfaces"][0]),
            "Nnodes": int(mesh_group["Nnodes"][0]),
        },
    }

    if n_partitions > 1:
        mesh_partition["mesh_numbers"]["Nfaces"] = int(mesh_group["Nfaces"][0])
        mesh_partition["rest_mesh_data"] = {
            "ghelsLoc": mesh_group["ghelsLoc"],
            "ghelsPro": mesh_group["ghelsPro"],
            "ghostFlp": mesh_group["ghostFlp"],
            "ghostLoc": mesh_group["ghostLoc"],
            "ghostPro": mesh_group["ghostPro"],
            "loc2glob_el": mesh_group["loc2glob_el"].T.astype(int) - 1,
            "loc2glob_fa": mesh_group["loc2glob_fa"].T.astype(int) - 1,
            "loc2glob_no": mesh_group["loc2glob_no"].T.astype(int) - 1,
        }
        mesh_partition["boundary_flags"] = mesh_group["boundaryFlag"].T.astype(int)
        mesh_partition["ghost_elements"] = mesh_group["ghostElems"][:, None].astype(bool)
        mesh_partition["ghost_faces"] = mesh_group["ghostFaces"][:, None].astype(bool)

    if n_partition == 1:
        mesh_partition["mesh_parameters"] = {
            "Ndim": int(mesh_group["Ndim"][0]),
            "nodes_per_element": int(mesh_group["Nnodesperelem"][0]),
            "nodes_per_face": int(mesh_group["Nnodesperface"][0]),
            "element_type": "triangle" if mesh_group["elemType"][0] == 0 else "quadrilateral",
        }
        if "elemSize" in mesh_group:
            mesh_partition["mesh_parameters"]["elemSize"] = mesh_group["elemSize"]
        if "toroidal" in mesh_group:
            mesh_partition["mesh_parameters"]["toroidal_angles"] = mesh_group["toroidal"]
        if "reference_element" in mesh_group:
            mesh_partition["reference_element"] = _normalize_reference_element(
                mesh_group["reference_element"], mesh_partition["mesh_parameters"],
            )

    return mesh_partition


def _normalize_reference_element(saved, mesh_parameters):
    """Read solver-written poloidal reference tables in the legacy reader's array layout."""
    version = np.asarray(saved["schema_version"]).item()
    if version != 1:
        raise ValueError(f"Unsupported reference-element schema version {version} in the solution file.")

    n_nodes = mesh_parameters["nodes_per_element"]
    n_edge_nodes = mesh_parameters["nodes_per_face"]
    n_faces = 3 if mesh_parameters["element_type"] == "triangle" else 4
    weights = np.asarray(saved["gauss_weights"])
    edge_weights = np.asarray(saved["edge_gauss_weights"])
    n_gauss, n_edge_gauss = weights.size, edge_weights.size
    if weights.shape != (n_gauss,) or edge_weights.shape != (n_edge_gauss,) or min(n_gauss, n_edge_gauss) == 0:
        raise ValueError("Reference-element quadrature weights in the solution must be nonempty vectors.")

    # HDF5 presents Fortran matrices with their axes reversed.
    ref = {"IPweights": weights, "IPweights1d": edge_weights[:, None]}
    for key, name, shape in (
        ("nodes", "NodesCoord", (n_nodes, 2)),
        ("gauss_points", "IPcoordinates", (n_gauss, 2)),
        ("shape", "N", (n_gauss, n_nodes)),
        ("shape_xi", "Nxi", (n_gauss, n_nodes)),
        ("shape_eta", "Neta", (n_gauss, n_nodes)),
        ("face_nodes", "faceNodes", (n_faces, n_edge_nodes)),
        ("edge_shape", "N1d", (n_edge_gauss, n_edge_nodes)),
        ("edge_shape_xi", "N1dxi", (n_edge_gauss, n_edge_nodes)),
        ("edge_nodes", "NodesCoord1d", (n_edge_nodes,)),
        ("edge_gauss_points", "IPcoordinates1d", (n_edge_gauss,)),
    ):
        array = np.asarray(saved[key]).T
        if array.shape != shape:
            raise ValueError(f"Reference-element {key} in the solution has shape {array.shape}, expected {shape}.")
        ref[name] = array if len(shape) == 2 else array[:, None]

    face_nodes = ref["faceNodes"]
    if not np.issubdtype(face_nodes.dtype, np.integer) or np.any((face_nodes < 1) | (face_nodes > n_nodes)):
        raise ValueError("Reference-element face nodes in the solution must be valid one-based indices.")
    ref["faceNodes"] = face_nodes - 1
    ref["innerNodes"] = np.setdiff1d(np.arange(1, n_nodes + 1), face_nodes)[None, :]
    ref["faceNodes1d"] = np.arange(n_edge_nodes)[None, :]
    ref["degree"] = np.asarray(saved["degree"]).reshape(1, 1)
    return ref


def load_mesh_data(meshpath, meshname_base, n_partitions):
    mesh_parameters = None
    reference_element = None
    raw_vertices = []
    raw_connectivity = []
    raw_connectivity_boundary = []
    raw_mesh_numbers = []
    raw_boundary_flags = []
    raw_ghost_elements = []
    raw_ghost_faces = []
    raw_rest_mesh_data = []

    for n_partition in range(1, n_partitions + 1):
        meshfile_name = _build_partition_filename(meshpath, meshname_base, n_partition, n_partitions)
        mesh_file = h5todict(meshfile_name)
        partition_data = _extract_mesh_partition(mesh_file, n_partition, n_partitions)

        if n_partition == 1:
            mesh_parameters = partition_data["mesh_parameters"]
            reference_element = partition_data.get("reference_element")

        raw_vertices.append(partition_data["vertices"])
        raw_connectivity.append(partition_data["connectivity"])
        raw_connectivity_boundary.append(partition_data["connectivity_boundary"])
        raw_mesh_numbers.append(partition_data["mesh_numbers"])

        if n_partitions > 1:
            raw_rest_mesh_data.append(partition_data["rest_mesh_data"])
            raw_boundary_flags.append(partition_data["boundary_flags"])
            raw_ghost_elements.append(partition_data["ghost_elements"])
            raw_ghost_faces.append(partition_data["ghost_faces"])

    return NormalizedMeshData(
        raw_vertices=raw_vertices,
        raw_connectivity=raw_connectivity,
        raw_connectivity_boundary=raw_connectivity_boundary,
        raw_mesh_numbers=raw_mesh_numbers,
        raw_boundary_flags=raw_boundary_flags,
        raw_ghost_elements=raw_ghost_elements,
        raw_ghost_faces=raw_ghost_faces,
        mesh_parameters=mesh_parameters,
        n_partitions=n_partitions,
        raw_rest_mesh_data=raw_rest_mesh_data,
        reference_element=reference_element,
    )
