"""Analytic gradient checks independent of either production transformation."""

from types import SimpleNamespace

import numpy as np
import pytest

from hdg_postprocess.core.solution import pointwise_fields, transport_postprocess
from hdg_postprocess.routines import interpolators


def _triangle_nodes(order):
    # The inverse coordinate map uses the first three nodes as the corners.
    corners = [(0, 0), (order, 0), (0, order)]
    lattice = [(i, j) for j in range(order + 1) for i in range(order + 1 - j)]
    return 2.0 * np.array(corners + [ij for ij in lattice if ij not in corners]) / order - 1.0


def _map_to_physical(points, geometry):
    u, v = ((np.asarray(points) + 1.0) / 2.0).T
    x = 1.7 * u + 0.45 * v
    y = 0.2 * u + 1.25 * v
    if geometry == "curved":
        x += 0.22 * u * v + 0.1 * v**2
        y += 0.18 * u**2 - 0.12 * u * v
    elif geometry == "rotated":
        angle = 0.7
        x, y = np.cos(angle) * x - np.sin(angle) * y, np.sin(angle) * x + np.cos(angle) * y
    return np.column_stack([0.8 + x, -0.4 + y])


@pytest.fixture(params=[
    (1, "skew"), (1, "rotated"), (2, "skew"), (2, "curved"),
    (4, "curved"), (8, "skew"), (8, "rotated"), (8, "curved"),
], ids=lambda case: f"P{case[0]}-{case[1]}")
def element(request):
    order, geometry = request.param
    nodes = _triangle_nodes(order)
    reference_points = np.array([[-0.72, -0.55], [-0.25, -0.6], [-0.6, 0.3]])
    return SimpleNamespace(
        order=order,
        nodes=nodes,
        vertices=_map_to_physical(nodes, geometry),
        reference_points=reference_points,
        points=_map_to_physical(reference_points, geometry),
        geometry_degree=2 if geometry == "curved" else 1,
    )


@pytest.fixture(params=["python", "compiled"])
def interpolation_backend(request, monkeypatch):
    names = ("_fast_orthopoly2d", "_fast_orthopoly2d_deriv_xieta", "_fast_evaluate_many_cached")
    if request.param == "compiled":
        if any(getattr(interpolators, name) is None for name in names):
            pytest.skip("Optional compiled interpolator extension is unavailable")
    else:
        for name in names:
            monkeypatch.setattr(interpolators, name, None)


def _fields(element):
    fields = ["R", "Z", "linear"]
    # A physical quadratic composed with quadratic geometry has degree four.
    if element.order >= 2 * element.geometry_degree:
        fields.append("quadratic")
    return fields


def _analytic_field(points, field):
    r, z = np.asarray(points).T
    if field == "R":
        return r, np.tile([1.0, 0.0], (len(r), 1))
    if field == "Z":
        return z, np.tile([0.0, 1.0], (len(r), 1))
    if field == "linear":
        return 2.0 + 3.0 * r - 2.0 * z, np.tile([3.0, -2.0], (len(r), 1))
    if field == "quadratic":
        return r**2 + 2.0 * r * z + 3.0 * z**2, np.column_stack([2.0 * r + 2.0 * z, 2.0 * r + 6.0 * z])
    raise ValueError(field)


def _interpolator(element, data):
    return interpolators.SoledgeHDG2DInterpolator(
        element.vertices, data[None, :], np.arange(len(element.nodes))[None, :],
        lambda r, z: 0, element.nodes, "triangle", element.order,
    )


@pytest.mark.parametrize("cache_order", ["gradient_first", "value_first", "batch_first"])
def test_interpolator_physical_gradients(element, interpolation_backend, cache_order):
    base = _interpolator(element, element.vertices[:, 0])
    for field in _fields(element):
        data, _ = _analytic_field(element.vertices, field)
        values, gradients = _analytic_field(element.points, field)
        # Sibling fields share geometry caches, as in solution interpolators.
        interpolator = interpolators.SoledgeHDG2DInterpolator.instance(base, data)
        if cache_order == "value_first":
            np.testing.assert_allclose([interpolator(*p) for p in element.points], values, atol=2e-8)
        elif cache_order == "batch_first":
            np.testing.assert_allclose(interpolator.evaluate_many(*element.points.T), values, atol=2e-8)
        for point, value, gradient in zip(element.points, values, gradients):
            np.testing.assert_allclose(interpolator.gradient(*point), gradient, rtol=2e-8, atol=2e-8)
            np.testing.assert_allclose(interpolator(*point), value, rtol=2e-8, atol=2e-8)
            np.testing.assert_allclose(interpolator.gradient(*point), gradient, rtol=2e-8, atol=2e-8)


def _reference_derivatives(element):
    """Differentiate equispaced Lagrange products in barycentric coordinates.

    N_ijk = prod_m (p*lambda_0-m)/i! * prod_m (p*lambda_1-m)/j!
            * prod_m (p*lambda_2-m)/k!, with i+j+k=p.
    This does not use the interpolator's orthogonal basis or Jacobian code.
    """
    def barycentric(points):
        xi, eta = points.T
        return np.column_stack([-(xi + eta) / 2.0, (xi + 1.0) / 2.0, (eta + 1.0) / 2.0])

    counts = np.rint(element.order * barycentric(element.nodes)).astype(int)
    bary = barycentric(element.reference_points)
    bary_grad = np.array([[-0.5, -0.5], [0.5, 0.0], [0.0, 0.5]])
    derivatives = np.empty((len(bary), len(counts), 2))
    for node, node_counts in enumerate(counts):
        value = np.ones(len(bary))
        gradient = np.zeros((len(bary), 2))
        for dim, count in enumerate(node_counts):
            for m in range(count):
                factor = (element.order * bary[:, dim] - m) / (m + 1)
                gradient = gradient * factor[:, None] + value[:, None] * element.order * bary_grad[dim] / (m + 1)
                value *= factor
        derivatives[:, node] = gradient
    return derivatives[:, :, 0], derivatives[:, :, 1]


def _gauss_solution(element, field):
    nxi, neta = _reference_derivatives(element)
    # Two separate elements exercise vectorization and connectivity indexing.
    vertices = np.concatenate([element.vertices, element.vertices + [2.3, 0.4]])
    connectivity = np.arange(len(vertices)).reshape(2, -1)
    data, _ = _analytic_field(vertices, field)
    return SimpleNamespace(
        mesh=SimpleNamespace(
            metadata=SimpleNamespace(reference_element={"Nxi": nxi, "Neta": neta}),
            global_state=SimpleNamespace(vertices=vertices, connectivity=connectivity),
        ),
        views=SimpleNamespace(glob=SimpleNamespace(
            equilibrium=SimpleNamespace(poloidal_flux=data[connectivity]),
        )),
    )


def test_gauss_physical_gradients(element):
    for field in _fields(element):
        solution = _gauss_solution(element, field)
        _, expected = _analytic_field(np.concatenate([element.points, element.points + [2.3, 0.4]]), field)
        np.testing.assert_allclose(
            transport_postprocess._gauss_grad_psi(solution), expected.reshape(2, -1, 2),
            rtol=2e-10, atol=2e-10,
        )


def test_pointwise_flux_normal(element, interpolation_backend):
    data, _ = _analytic_field(element.vertices, "linear")
    solution = SimpleNamespace(interpolators=SimpleNamespace(
        solution=[], psi=_interpolator(element, data),
    ))
    expected = np.array([3.0, -2.0]) / np.sqrt(13.0)
    for point in element.points:
        np.testing.assert_allclose(pointwise_fields.flux_normal(solution, *point), expected, atol=2e-8)


@pytest.mark.parametrize("method", ["gauss_band", "gauss_shell"])
def test_transport_flux_normal_projections(element, monkeypatch, method):
    solution = _gauss_solution(element, "linear")
    shape = (2, len(element.points))
    solution.metadata = SimpleNamespace(flags=SimpleNamespace(
        combined_to_full=True, combined_gauss=True, gauss_phys_initialized=True,
    ))
    solution.mesh.metadata.flags = SimpleNamespace(gauss_volumes_initialized=True)
    solution.mesh.geometry = SimpleNamespace(gauss_volumes=np.arange(1, 1 + np.prod(shape)).reshape(shape))
    solution._phys_idx = {b"Te": 0, b"rho": 1}
    # Exact saved physical gradients, independent of polynomial differentiation.
    solution.views.gauss = SimpleNamespace(
        solution=SimpleNamespace(physical=np.broadcast_to([10.0, 4.0], (*shape, 2))),
        gradient=SimpleNamespace(physical=np.broadcast_to([[-2.0, 1.0], [-1.0, 0.5]], (*shape, 2, 2))),
    )
    monkeypatch.setattr(transport_postprocess.surface_ops, "rho_field", lambda solution, target: np.full(shape, 0.8))
    actual = transport_postprocess._flux_normal_gradient_inputs(
        solution, [0.8], edge_minor_radius=0.5, method=method, width=0.01,
    )
    # grad(psi)=(3,-2), so grad(Te).normal=-8/sqrt(13),
    # grad(n).normal=-4/sqrt(13).
    expected_te = 0.5 * 8.0 / (10.0 * np.sqrt(13.0))
    expected_pe = expected_te + 0.5 * 4.0 / (4.0 * np.sqrt(13.0))
    np.testing.assert_allclose(actual, [[expected_te], [expected_pe]], rtol=2e-10, atol=2e-10)
