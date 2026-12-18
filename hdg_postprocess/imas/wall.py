"""Use an IMAS poloidal wall outline to define the initial HDG domain."""

from pathlib import Path
from shutil import which
import subprocess

import numpy as np

from .wall_curves import WallCurve, fit_wall_curves


def join_wall_surfaces(surfaces, *, close_open_outline=False):
    """Join one closed contour and return any named pump and puff spans.

    Each surface is a (name, R–Z array) pair, as returned by
    load_imas_wall_surfaces(). Units of a split contour must be in order.
    Span endpoints are vertex indices on the closed contour.
    Set close_open_outline to connect the endpoints of a single open outline.
    """
    units = [(name, np.asarray(points, dtype=float)) for name, points in surfaces]
    if not units:
        raise ValueError("Choose an IMAS wall description with a closed poloidal contour")
    points, spans = [], {}
    offset = 0
    for _, coordinates in units:
        if (coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 2
                or not np.isfinite(coordinates).all()):
            raise ValueError("Each wall unit needs at least two finite R–Z points")
    if len(units) == 1:
        name, coordinates = units[0]
        if not np.allclose(coordinates[-1], coordinates[0], atol=1e-8, rtol=0):
            if not close_open_outline:
                raise ValueError("This wall outline is open. Preview the gap and choose whether to close it.")
            units[0] = name, np.vstack((coordinates, coordinates[0]))
    for i, (name, coordinates) in enumerate(units):
        following = units[(i + 1) % len(units)][1]
        if not np.allclose(coordinates[-1], following[0], atol=1e-8, rtol=0):
            raise ValueError("Choose a single closed contour made of contiguous wall units")
        points.extend(coordinates[:-1])
        role = name.strip().casefold()
        if role in ("pump", "puff"):
            spans.setdefault(role, []).append((offset, offset + len(coordinates) - 1))
        offset += len(coordinates) - 1
    outline = np.asarray(points)
    _check_outline(outline)
    return outline, {role: [(first, last % offset) for first, last in ranges]
                     for role, ranges in spans.items()}


def prepare_wall_outline(surfaces, equilibrium):
    """Prepare a wall for editing and return any gap the user must confirm."""
    open_outline = len(surfaces) == 1 and not np.allclose(
        surfaces[0][1][0], surfaces[0][1][-1], atol=1e-8, rtol=0,
    )
    outline, spans = join_wall_surfaces(surfaces, close_open_outline=open_outline)
    lower = [equilibrium.r[0], equilibrium.z[0]]
    upper = [equilibrium.r[-1], equilibrium.z[-1]]
    if np.any(outline < lower) or np.any(outline > upper):
        raise ValueError("The selected wall extends outside the equilibrium grid.")
    gap = float(np.linalg.norm(outline[-1] - outline[0])) if open_outline else None
    return outline, spans, gap


def _check_outline(outline):
    if (outline.ndim != 2 or outline.shape[1] != 2 or len(outline) < 3
            or not np.isfinite(outline).all() or np.any(outline[:, 0] <= 0)):
        raise ValueError("Use a closed poloidal contour with at least three finite points at R > 0")
    edges = np.roll(outline, -1, axis=0) - outline
    if np.any(np.linalg.norm(edges, axis=1) < 1e-10):
        raise ValueError("Wall outline contains repeated adjacent points")
    signed_area = np.sum(outline[:, 0] * edges[:, 1] - outline[:, 1] * edges[:, 0])
    if np.isclose(signed_area, 0.0, atol=1e-12):
        raise ValueError("Wall outline encloses no area")
    return edges, signed_area


def _wall_roles(nvertices, pump, puff):
    roles = np.full(nvertices, "wall", dtype="<U4")
    for role, spans in (("pump", pump), ("puff", puff)):
        for first, last in spans:
            if not (0 <= first < nvertices and 0 <= last < nvertices) or first == last:
                raise ValueError(f"{role.title()} needs two distinct wall vertices")
            edges = (first + np.arange((last - first) % nvertices)) % nvertices
            if np.any(roles[edges] != "wall"):
                raise ValueError("Pump and puff spans must be disjoint")
            roles[edges] = role
    return roles


def write_wall_geometry(path, outline, *, pump, puff, mesh_size, max_mesh_size=None,
                        curve_tolerance=None, corner_radius=0.0, corner_angle_deg=35.0, holes=()):
    """Write a tagged Gmsh geometry from ordered R–Z samples.

    Supply contiguous, nonoverlapping spans as lists of (first, last) vertex
    indices in the exterior outline. Each span goes forward, including across
    index 0. Holes are separate rings with wall boundary conditions. Supply
    rings without a repeated closing point.

    With a curve tolerance in metres, simplify nearly straight spans and fit
    piecewise cubic Bezier splines to smooth spans. A positive corner radius
    rounds sharp wall-to-wall joins and is reduced when adjacent legs are
    short. Tag transition vertices are retained. The mesh sizes are in metres.
    """
    outline = np.asarray(outline, dtype=float)
    if not np.isfinite(mesh_size) or mesh_size <= 0:
        raise ValueError("Choose a positive mesh size in metres")
    if max_mesh_size is not None and (not np.isfinite(max_mesh_size) or max_mesh_size <= 0):
        raise ValueError("Choose a positive maximum mesh size in metres")
    _, signed_area = _check_outline(outline)
    roles = _wall_roles(len(outline), pump, puff)
    rings, signs = [(outline, roles)], [signed_area]
    for hole in holes:
        points = np.asarray(hole, dtype=float)
        _, area = _check_outline(points)
        rings.append((points, np.full(len(points), "wall")))
        signs.append(-area)
    if curve_tolerance is not None or corner_radius != 0 or len(rings) > 1:
        fitted = fit_wall_curves(rings, tolerance=0.0 if curve_tolerance is None else curve_tolerance,
                                 corner_radius=corner_radius, corner_angle_deg=corner_angle_deg)
    else:
        fitted = [[WallCurve("Line", np.array([start, end]), role) for start, end, role
                   in zip(outline, np.roll(outline, -1, axis=0), roles)]]
    lines = ["// SolEdge-HDG poloidal wall, R and Z in metres", "Mesh.MshFileVersion = 2.2;",
             "Mesh.Binary = 0;", "Mesh.ElementOrder = 1;",
             "Mesh.MeshSizeExtendFromBoundary = 0;"]
    if max_mesh_size is not None:
        lines.append(f"Mesh.MeshSizeMax = {max_mesh_size:.16g};")
    points, point_sizes, entities = {}, {}, []
    physical = {"wall": [], "pump": [], "puff": []}
    tag = 0
    for loop_id, (curves, area) in enumerate(zip(fitted, signs), 1):
        ids = []
        for kind, controls, role in curves:
            point_ids = []
            for r, z in controls:
                key = (r, z)
                if key not in points:
                    points[key] = len(points) + 1
                point_ids.append(points[key])
            if kind != "Line":
                # Resolve bends in the linear mesh before HDG moves high-order nodes onto the CAD.
                bend_size = 0.45 * np.linalg.norm(controls[-1] - controls[0])
                for node in (point_ids[0], point_ids[-1]):
                    point_sizes[node] = min(point_sizes.get(node, mesh_size), bend_size)
            if area < 0:
                # HDG needs each exported boundary edge to run in the same direction
                # as the adjacent triangle face. A negative loop tag alone does not
                # change the orientation of Gmsh's exported line elements.
                point_ids.reverse()
            tag += 1
            entities.append(f"{kind}({tag}) = {{{', '.join(map(str, point_ids))}}};")
            ids.append(tag)
            physical[role].append(tag)
        if area < 0:
            ids.reverse()
        entities.append(f"Curve Loop({loop_id}) = {{{', '.join(map(str, ids))}}};")
    for (r, z), node in points.items():
        target = point_sizes.get(node, mesh_size)
        lines.append(f"Point({node}) = {{{r:.16g}, {z:.16g}, 0, {target:.16g}}};")
    if point_sizes:
        # Delaunay handles the size transition from small bends into the bulk.
        lines.append("Mesh.Algorithm = 5;")
    lines.extend(entities)
    loops = ", ".join(map(str, range(1, len(fitted) + 1)))
    lines.append(f"Plane Surface(1) = {{{loops}}};")
    for role, name, tag in (("wall", "OUT", 2), ("pump", "PUMP", 5), ("puff", "PUFF", 6)):
        if physical[role]:
            ids = ", ".join(map(str, physical[role]))
            lines.append(f'Physical Curve("{name}", {tag}) = {{{ids}}};')
    lines.append('Physical Surface("DOM", 4) = {1};')
    path = Path(path)
    with path.open("x", encoding="ascii") as output:
        output.write("\n".join(lines) + "\n")
    return path


_WALL_COLORS = {"wall": "0.55", "pump": "tab:blue", "puff": "tab:orange"}


def _short_wall_span(arclength, first, last):
    length = (arclength[last] - arclength[first]) % arclength[-1]
    return (first, last) if length <= arclength[-1] / 2 else (last, first)


def wall_span_picker(outline, *, defaults=None, closing_edge=False):
    """Return a zoomable wall editor and a callable yielding its selected spans."""
    import ipywidgets as widgets
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from .dashboard import notebook_figure_canvas

    outline = np.asarray(outline, dtype=float)
    edges, _ = _check_outline(outline)
    arclength = np.r_[0., np.cumsum(np.linalg.norm(edges, axis=1))]
    segments = np.stack((outline, outline + edges), axis=1)
    chosen = {role: list((defaults or {}).get(role, ())) for role in ("puff", "pump")}
    history = []
    first = None

    mode = widgets.ToggleButtons(options=[("Inspect", None), ("Add puff", "puff"), ("Add pump", "pump")])
    undo = widgets.Button(description="Undo", disabled=True)
    clear = {role: widgets.Button(description=f"Clear {role}") for role in chosen}
    prompt, selection = widgets.Label(), widgets.Label()
    fig = Figure(figsize=(7, 5), layout="constrained")
    ax = fig.subplots()
    canvas = notebook_figure_canvas(fig)
    wall = LineCollection(segments[:-1] if closing_edge else segments, linewidths=2)
    ax.add_collection(wall)
    if closing_edge:
        closing = LineCollection(segments[-1:], linewidths=2.5, linestyles="dashed")
        ax.add_collection(closing)
    ax.scatter(*outline.T, s=6, color="0.55", alpha=0.4)
    marker, = ax.plot([], [], "o", color="black", markersize=6, zorder=4)
    ax.set(xlabel="R [m]", ylabel="Z [m]", aspect="equal")
    ax.autoscale()
    handles = [Line2D([], [], color=_WALL_COLORS[role], label=role.title()) for role in chosen]
    if closing_edge:
        handles.append(Line2D([], [], color="0.55", ls="--", label="Closing segment"))
    ax.legend(handles=handles)

    def spans():
        return {role: list(values) for role, values in chosen.items()}

    def redraw():
        roles = _wall_roles(len(outline), **chosen)
        colors = [_WALL_COLORS[role] for role in roles]
        wall.set_color(colors[:-1] if closing_edge else colors)
        if closing_edge:
            closing.set_color(colors[-1])
        if first is None:
            marker.set_data([], [])
        else:
            marker.set_data([outline[first, 0]], [outline[first, 1]])
        selection.value = " · ".join(f"{role.title()} {len(values)} span(s)" for role, values in chosen.items())
        undo.disabled = not history
        for role, button in clear.items():
            button.disabled = not chosen[role]
        canvas.draw_idle()

    def select_mode(_=None):
        nonlocal first
        first = None
        prompt.value = (f"Click the first {mode.value} endpoint."
                        if mode.value else "Zoom or pan, then choose Add puff or Add pump.")
        redraw()

    def click(event):
        nonlocal first
        role = mode.value
        if role is None or event.inaxes != ax or event.button != 1 or canvas.toolbar.mode:
            return
        distances = np.linalg.norm(ax.transData.transform(outline) - [event.x, event.y], axis=1)
        vertex = int(distances.argmin())
        if distances[vertex] > 16:
            prompt.value = "Click near a point on the wall outline."
            return
        if first is None:
            first = vertex
            prompt.value = f"Click the other {role} endpoint."
            redraw()
            return
        if vertex == first:
            prompt.value = "Choose a different endpoint."
            return
        candidate = spans()
        candidate[role].append(_short_wall_span(arclength, first, vertex))
        try:
            _wall_roles(len(outline), **candidate)
        except ValueError as exc:
            prompt.value = str(exc)
            return
        history.append(spans())
        chosen.update(candidate)
        mode.value = None
        prompt.value = f"Added a {role} span along the shorter arc."

    def undo_change(_):
        chosen.update(history.pop())
        select_mode()

    def clear_role(role):
        history.append(spans())
        chosen[role].clear()
        select_mode()

    mode.observe(select_mode, names="value")
    canvas.mpl_connect("button_press_event", click)
    undo.on_click(undo_change)
    for role, button in clear.items():
        button.on_click(lambda _, role=role: clear_role(role))
    select_mode()
    return widgets.VBox((mode, widgets.HBox((undo, *clear.values())), prompt, selection, canvas)), spans


def mesh_wall_geometry(geometry, output, *, executable=None, environment=None):
    """Generate a mesh, optionally using the same shell setup as the solver."""
    geometry, output = Path(geometry).resolve(), Path(output).resolve()
    options = ["-2", str(geometry), "-format", "msh2", "-o", str(output), "-v", "2"]
    if environment:
        setup = """
source "$1"
gmsh=$2
shift 2
gmsh=${gmsh:-${GMSH_EXECUTABLE:-}}
if [[ -z "$gmsh" && -n "${MHDG_GMSH_DIR:-}" && -x "$MHDG_GMSH_DIR/bin/gmsh" ]]; then
    gmsh="$MHDG_GMSH_DIR/bin/gmsh"
fi
exec "${gmsh:-gmsh}" "$@"
"""
        command = ["bash", "-ec", setup, "gmsh", str(Path(environment).expanduser().resolve()),
                   executable or "", *options]
    else:
        gmsh = executable or which("gmsh")
        if gmsh is None:
            raise FileNotFoundError("Set GMSH_EXECUTABLE or put gmsh on PATH to generate the mesh.")
        command = [gmsh, *options]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Gmsh did not finish generating the mesh within 60 seconds.") from exc
    if result.returncode or not output.is_file():
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError(f"Gmsh could not generate the mesh. {' '.join(detail[-2:])}")
    return output


_GMSH_LINES = {1, 8, 26, 27, 28, *range(62, 67)}
_GMSH_TRIANGLES = {2, 9, *range(20, 26), *range(42, 47), *range(52, 57)}
_GMSH_QUADS = {3, 10, 16, *range(36, 42), *range(47, 52), *range(57, 62)}


def plot_startup_mesh(path):
    """Plot the initial mesh and report edge size and physical tag counts."""
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    from .input import read_gmsh_nodes

    cells = []
    boundary = {"pump": [], "puff": []}
    tags = {5: "pump", 6: "puff"}
    with Path(path).open(encoding="ascii") as stream:
        node_ids, rz = read_gmsh_nodes(stream)
        coordinates = dict(zip(node_ids, rz))
        if not any(line.strip() == "$Elements" for line in stream):
            raise ValueError("The mesh has no elements to preview.")
        for _ in range(int(next(stream))):
            _, kind, ntags, *rest = map(int, next(stream).split())
            nodes = rest[ntags:]
            if kind in _GMSH_TRIANGLES or kind in _GMSH_QUADS:
                corners = 3 if kind in _GMSH_TRIANGLES else 4
                cells.append([coordinates[i] for i in [*nodes[:corners], nodes[0]]])
            elif kind in _GMSH_LINES and ntags and rest[0] in tags:
                boundary[tags[rest[0]]].append([coordinates[i] for i in [nodes[0], *nodes[2:], nodes[1]]])
    if not cells:
        raise ValueError("The mesh has no supported poloidal triangles or quadrilaterals.")

    figure = Figure(figsize=(7, 5), layout="constrained")
    ax = figure.subplots()
    ax.add_collection(LineCollection(cells, colors="0.65", linewidths=0.45))
    for role, curves in boundary.items():
        if curves:
            ax.add_collection(LineCollection(curves, colors=_WALL_COLORS[role], linewidths=2.5, label=role.title()))
    ax.autoscale()
    ax.set(xlabel="R [m]", ylabel="Z [m]", aspect="equal")
    if any(boundary.values()):
        ax.legend()
    longest_edge = max(np.linalg.norm(np.diff(cell, axis=0), axis=1).max() for cell in cells)
    stats = {"cells": len(cells), "longest_corner_edge_m": float(longest_edge)}
    stats.update({role: len(curves) for role, curves in boundary.items()})
    return figure, stats
