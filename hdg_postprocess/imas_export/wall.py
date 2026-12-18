"""Store the tagged computational wall and recoverable HDG startup inputs."""

import base64
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np


def _initial_solution(directory):
    # Also works for a replay containing only a subset of the original outputs.
    from ..imas.dashboard import SolutionSeries

    snapshots = SolutionSeries(Path(directory) / "outputs").scan()
    if not snapshots:
        raise ValueError("Save the first HDG solution before publishing its wall and mesh")
    return snapshots[0][1]


def _read_mesh(path):
    with h5py.File(path, "r") as data:
        mesh = data["mesh"]
        arrays = {key: mesh[key][()] for key in ("X", "T", "Tb", "boundaryFlag")}
        for key in ("nodes", "face_nodes", "degree"):
            if f"reference_element/{key}" in mesh:
                arrays[key] = mesh[f"reference_element/{key}"][()]
        time = data.get("simulation_parameters/time/Current_time_seconds")
        seconds = float(time[()].item()) if time is not None else None
        boundary_flags = data.get("simulation_parameters/physics/boundary_flags")
        conditions = boundary_flags[()].ravel() if boundary_flags is not None else None
    return arrays, seconds, conditions


def mesh_wall_surfaces(arrays, conditions=None):
    """Order native high-order boundary edges into contiguous tagged wall units."""
    coordinates = arrays["X"].T
    edges = arrays["Tb"].T - 1
    flags = arrays["boundaryFlag"].ravel()
    if conditions is not None:
        codes = np.zeros_like(flags)
        valid = (flags > 0) & (flags <= len(conditions))
        codes[valid] = conditions[flags[valid] - 1]
        roles = {55: "Pump", 56: "Puff"}
        flags = codes
    else:
        roles = {5: "Pump", 6: "Puff"}
    adjacency = {}
    for i, edge in enumerate(edges):
        for node in (edge[0], edge[-1]):
            adjacency.setdefault(node, []).append(i)
    if any(len(incident) != 2 for incident in adjacency.values()):
        raise ValueError("Saved boundary edges do not form closed contours")

    remaining = set(range(len(edges)))
    surfaces = []
    while remaining:
        first = min(remaining)
        node = start = edges[first, 0]
        ring = []
        while True:
            i = next(i for i in adjacency[node] if i in remaining)
            edge = edges[i]
            if edge[0] != node:
                edge = edge[::-1]
            ring.append((int(flags[i]), edge))
            remaining.remove(i)
            node = edge[-1]
            if node == start:
                break
        # Begin at a tag transition so a span crossing the indexing seam stays one unit.
        transition = next((i for i in range(len(ring)) if ring[i][0] != ring[i-1][0]), 0)
        ring = ring[transition:] + ring[:transition]
        points = []
        role = None
        for flag, edge in ring:
            name = roles.get(flag, "Wall")
            if name != role and points:
                surfaces.append((role, coordinates[points]))
                points = []
            if not points:
                points.append(edge[0])
            points.extend(edge[1:])
            role = name
        surfaces.append((role, coordinates[points]))
    return surfaces


def run_wall_surfaces(directory):
    """Read the actual wall of the earliest available solution in a run."""
    arrays, _, conditions = _read_mesh(_initial_solution(directory))
    return mesh_wall_surfaces(arrays, conditions)


def _encoded(raw):
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")


def _run_payload(directory):
    directory = Path(directory)
    arrays, seconds, conditions = _read_mesh(_initial_solution(directory))
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    mesh_bytes = buffer.getvalue()
    files = {}
    geometry = directory / "geometry.geo"
    if geometry.is_file():
        files["geometry.geo"] = _encoded(geometry.read_bytes())
    mesh = next((path for path in (directory / "mesh.msh", directory / "res/mesh_from_geometry.msh")
                 if path.is_file()), None)
    if mesh is not None:
        files["mesh.msh"] = _encoded(mesh.read_bytes())
    payload = {
        "schema": "hdg_startup_mesh_v1",
        "solution_time_s": seconds,
        "polynomial_degree": int(arrays["Tb"].shape[0] - 1),
        "mesh_archive": base64.b64encode(mesh_bytes).decode("ascii"),
        "startup_files": files,
    }
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return arrays, payload, conditions


def _wall_payload(wall):
    try:
        payload = json.loads(str(wall.code.parameters))
    except (ValueError, AttributeError):
        return None
    return payload if isinstance(payload, dict) and payload.get("schema") == "hdg_startup_mesh_v1" else None


def put_run_wall(entry, directory, *, occurrence=None):
    """Publish the startup wall and exact native mesh once, preserving other occurrences."""
    import imas

    arrays, payload, conditions = _run_payload(directory)
    occurrences = entry.list_all_occurrences("wall")
    for index in occurrences if occurrence is None else [occurrence]:
        if index not in occurrences:
            continue
        existing = _wall_payload(entry.get("wall", index, lazy=True, autoconvert=False))
        if existing and existing["sha256"] == payload["sha256"]:
            return int(index)
        if occurrence is not None:
            raise ValueError(f"Wall occurrence {occurrence} already belongs to a different mesh")
    if occurrence is None:
        occurrence = max(occurrences, default=-1) + 1

    wall = entry.factory.wall()
    wall.ids_properties.homogeneous_time = imas.ids_defs.IDS_TIME_MODE_INDEPENDENT
    wall.ids_properties.comment = "HDG computational wall with tagged pump and puff and the native startup mesh."
    wall.code.name = "SOLEDGE-HDG"
    wall.code.parameters = json.dumps(payload, sort_keys=True)
    wall.description_2d.resize(1)
    description = wall.description_2d[0]
    description.type.name = "HDG simulated wall"
    surfaces = mesh_wall_surfaces(arrays, conditions)
    description.limiter.unit.resize(len(surfaces))
    for unit, (name, points) in zip(description.limiter.unit, surfaces):
        unit.name = name
        unit.outline.r = points[:, 0]
        unit.outline.z = points[:, 1]
        if hasattr(unit, "closed"):
            unit.closed = int(np.array_equal(points[0], points[-1]))
    wall.validate()
    entry.put(wall, occurrence)
    return int(occurrence)


def save_run_wall(directory, uri, *, occurrence=None, dd_version=None):
    """Save to a writable IMAS URI or netCDF entry; choose an unused wall occurrence by default."""
    import imas

    if not str(uri).startswith("imas:"):
        uri = Path(uri).expanduser().resolve()
        uri.parent.mkdir(parents=True, exist_ok=True)
    if dd_version is None:
        with imas.DBEntry(str(uri), "a") as entry:
            occurrences = entry.list_all_occurrences("wall")
            if not occurrences:
                return put_run_wall(entry, directory, occurrence=occurrence)
            existing = entry.get("wall", occurrences[0], lazy=True, autoconvert=False)
            dd_version = str(existing.ids_properties.version_put.data_dictionary) or None
    with imas.DBEntry(str(uri), "a", dd_version=dd_version) as entry:
        return put_run_wall(entry, directory, occurrence=occurrence)


def load_wall_mesh(selection):
    """Return stored HDG provenance when the selected wall was published by HDG."""
    import imas

    with imas.DBEntry(selection.uri, "r", dd_version=selection.dd_version) as entry:
        return _wall_payload(entry.get("wall", selection.occurrence, lazy=True, autoconvert=False))


def native_wall_mesh(payload):
    """Recover the exact solver node coordinates, connectivity and boundary flags."""
    with np.load(BytesIO(base64.b64decode(payload["mesh_archive"])), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def restore_wall_inputs(payload, directory):
    """Extract the original self-contained startup files into a local directory."""
    result = {}
    for name in ("geometry.geo", "mesh.msh"):
        if name in payload["startup_files"]:
            path = Path(directory) / name
            path.write_bytes(gzip.decompress(base64.b64decode(payload["startup_files"][name])))
            result[name] = path
    return result
