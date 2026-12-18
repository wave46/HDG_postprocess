"""Fit Gmsh boundary curves to sampled poloidal contours in metres."""

from typing import NamedTuple

import numpy as np
from matplotlib.path import Path


class WallCurve(NamedTuple):
    kind: str
    points: np.ndarray
    role: str


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _intersects(start, end, starts, ends):
    lo = np.maximum(np.minimum(start, end), np.minimum(starts, ends))
    hi = np.minimum(np.maximum(start, end), np.maximum(starts, ends))
    near = np.all(lo <= hi, axis=1)
    a, b = starts[near], ends[near]
    ab = b - a
    x, y = _cross(end - start, a - start), _cross(end - start, b - start)
    p, q = _cross(ab, start - a), _cross(ab, end - a)
    return np.any((x * y <= 0) & (p * q <= 0))


def _check_rings(rings):
    paths = [Path(np.vstack((ring, ring[0])), closed=True) for ring in rings]
    ends = [np.roll(ring, -1, axis=0) for ring in rings]
    for i, points in enumerate(rings):
        if np.any(points[:, 0] <= 0):
            raise ValueError("The wall curves must stay at R > 0")
        edges = ends[i] - points
        previous = np.roll(edges, 1, axis=0)
        if np.any((abs(_cross(previous, edges)) <= 1e-13 * np.linalg.norm(previous, axis=1)
                   * np.linalg.norm(edges, axis=1)) & (np.sum(previous * edges, axis=1) < 0)):
            raise ValueError("The wall contour doubles back along an edge")
        if i and not paths[0].contains_points(points).all():
            raise ValueError("Each hole must stay within the exterior wall")
        for j, (start, end) in enumerate(zip(points, ends[i])):
            before_closure = len(points) - (j == 0)
            if _intersects(start, end, points[j + 2:before_closure], ends[i][j + 2:before_closure]):
                raise ValueError("The wall contour crosses or touches itself")
            for other, other_ends in zip(rings[:i], ends[:i]):
                if _intersects(start, end, other, other_ends):
                    raise ValueError("Wall contours intersect or touch")
        for j in range(1, i):
            if paths[j].contains_point(points[0]) or paths[i].contains_point(rings[j][0]):
                raise ValueError("Wall holes must be disjoint")


def _chord_distances(start, end, samples):
    chord = end - start
    offsets = samples - start
    length2 = chord @ chord
    fraction = np.zeros(len(samples)) if length2 == 0 else np.clip(offsets @ chord / length2, 0, 1)
    return np.linalg.norm(offsets - fraction[:, None] * chord, axis=1)


def _simplify(points, anchors, tolerance):
    """Keep tag transitions and corner vertices while reducing chord error."""
    starts = np.flatnonzero(anchors)
    pending = list(zip(starts, np.r_[starts[1:], starts[0] + len(points)]))
    vertices = np.vstack((points, points))
    keep = anchors.copy()
    while pending:
        start, end = pending.pop()
        if end - start <= 1:
            continue
        distances = _chord_distances(vertices[start], vertices[end], vertices[start + 1:end])
        farthest = distances.argmax()
        if distances[farthest] > tolerance:
            split = start + 1 + farthest
            keep[split % len(points)] = True
            pending.extend(((start, split), (split, end)))
    return keep


def _straight_spans(points, keep, tolerance):
    # Require evidence from interior samples before treating a span as straight.
    indices = np.flatnonzero(keep)
    vertices = np.vstack((points, points))
    stops = np.r_[indices[1:], indices[0] + len(points)]
    return np.array([end - start >= 3 and
                     _chord_distances(vertices[start], vertices[end], vertices[start + 1:end]).max() <= tolerance / 4
                     for start, end in zip(indices, stops)])


def _turns(tangents):
    incoming = np.roll(tangents, 1, axis=0)
    return np.arctan2(_cross(incoming, tangents), np.sum(incoming * tangents, axis=1))


def _fit_ring(points, roles, tolerance, radius, corner_angle):
    edges = np.roll(points, -1, axis=0) - points
    sharp = abs(_turns(edges / np.linalg.norm(edges, axis=1)[:, None])) >= corner_angle
    anchors = sharp | (roles != np.roll(roles, 1))
    if anchors.sum() < 3:
        anchors[np.arange(3) * len(points) // 3] = True
    keep = _simplify(points, anchors, max(tolerance / 2, 1e-12))
    straight = _straight_spans(points, keep, tolerance)
    points, roles, sharp = points[keep], roles[keep], sharp[keep]
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 1e-10):
        raise ValueError("Reduce the curve tolerance to retain distinct wall vertices")
    outgoing = edges / lengths[:, None]
    incoming = np.roll(outgoing, 1, axis=0)
    turns = _turns(outgoing)
    sharp |= abs(turns) >= corner_angle
    tangents = incoming + outgoing
    was_straight = np.roll(straight, 1)
    # Carry the line direction into a neighbouring spline at a smooth join.
    tangents[straight & ~was_straight] = outgoing[straight & ~was_straight]
    tangents[was_straight & ~straight] = incoming[was_straight & ~straight]
    tangents[sharp] = outgoing[sharp]
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    starts, ends = points.copy(), points.copy()
    fillets = {}
    if radius > 0:
        corners = np.flatnonzero(sharp & (roles == "wall") & (np.roll(roles, 1) == "wall"))
        for i in corners:
            turn = turns[i]
            if not corner_angle <= abs(turn) < np.pi - 1e-4:
                continue
            trim_per_radius = np.tan(abs(turn) / 2)
            trim = min(radius * trim_per_radius, 0.4 * lengths[i - 1], 0.4 * lengths[i])
            if trim < 1e-8:
                continue
            ends[i] = points[i] - trim * incoming[i]
            starts[i] = points[i] + trim * outgoing[i]
            normal = np.array([-incoming[i, 1], incoming[i, 0]])
            center = ends[i] + np.copysign(trim / trim_per_radius, turn) * normal
            fillets[i] = WallCurve("Circle", np.array([ends[i], center, starts[i]]), "wall")

    curves = []
    for i, role in enumerate(roles):
        j = (i + 1) % len(points)
        start, end = starts[i], ends[j]
        t0 = outgoing[i] if sharp[i] else tangents[i]
        t1 = incoming[j] if sharp[j] else tangents[j]
        # A cubic's control polygon bounds its lateral deviation from the chord.
        direction = outgoing[i]
        deviations = abs(_cross(direction, np.array([t0, t1])))
        if straight[i] or tolerance == 0 or deviations.max() <= 1e-10 or min(t0 @ direction, t1 @ direction) <= 0:
            curves.append(WallCurve("Line", np.array([start, end]), role))
        else:
            handles = np.minimum(np.linalg.norm(end - start) / 3, (tolerance / 2) / np.maximum(deviations, 1e-15))
            curves.append(WallCurve("Bezier", np.array([start, start + handles[0] * t0,
                                                        end - handles[1] * t1, end]), role))
        if j in fillets:
            curves.append(fillets[j])
    return curves


def _sample_ring(curves):
    t = np.linspace(0, 1, 13)[:-1, None]
    bezier = np.hstack(((1 - t)**3, 3 * t * (1 - t)**2, 3 * t**2 * (1 - t), t**3))
    samples = []
    for kind, points, _ in curves:
        if kind == "Line":
            samples.append(points[:1])
        elif kind == "Bezier":
            samples.append(bezier @ points)
        else:
            start, center, end = points
            a, b = start - center, end - center
            theta = np.arctan2(a[1], a[0]) + t[:, 0] * np.arctan2(_cross(a, b), a @ b)
            samples.append(center + np.linalg.norm(a) * np.column_stack((np.cos(theta), np.sin(theta))))
    return np.vstack(samples)


def fit_wall_curves(rings, *, tolerance, corner_radius, corner_angle_deg):
    """Fit lines, cubic splines and tangent circular fillets to exterior and hole rings."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Choose a finite, nonnegative wall curve tolerance in metres")
    if not np.isfinite(corner_radius) or corner_radius < 0:
        raise ValueError("Choose a finite, nonnegative corner radius in metres")
    if not 0 < corner_angle_deg < 180:
        raise ValueError("Choose a corner turn threshold between 0 and 180 degrees")
    _check_rings([points for points, _ in rings])
    fitted = [_fit_ring(points, roles, tolerance, corner_radius, np.radians(corner_angle_deg))
              for points, roles in rings]
    _check_rings([_sample_ring(curves) for curves in fitted])
    return fitted
