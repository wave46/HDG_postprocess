import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pytest
from types import SimpleNamespace as NS

from hdg_postprocess.api.mesh.facades.plot import MeshPlot
from test_transport_1d_postprocess import _make_transport_solution, _transport_payload, _shaped_solution


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _mesh_solution():
    sol = _shaped_solution()
    connectivity = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    mesh = NS(global_state=NS(vertices=np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]])),
              metadata=NS(flags=NS(connectivity_big_initialized=True),
                          extent=dict(minr=0., maxr=1., minz=0., maxz=1.)),
              geometry=NS(connectivity_big=connectivity), assembly=NS(full=lambda: None))
    mesh.plot = MeshPlot(mesh)
    sol._mesh = mesh
    sol.metadata.flags.combined_simple_solution = True
    sol.views.simple.equilibrium.rho_pol_norm = np.array([.94, .94, 1., 1.2, 1.2])
    sol.views.simple.equilibrium.topology_region = np.array([1, 3, 1, 2, 0])
    return sol


def test_transport_profiles_defaults_and_comparison_overlay():
    sol = _make_transport_solution(_transport_payload())
    fig, axes, data = sol.plot.transport_profiles(label="final")
    assert axes.shape == (2, 3)
    assert not axes.flat[-1].axison
    assert all(ax.get_yscale() == "log" for ax in axes.flat[:4])
    assert axes.flat[4].get_yscale() == "linear"
    assert "m$^2$/s" in axes.flat[0].get_ylabel()
    assert "m/s" in axes.flat[4].get_ylabel()
    second_fig, second_axes, _ = sol.plot.transport_profiles(axes=axes, label="initial", ls="--")
    assert second_fig is fig
    for ax in second_axes.flat[:5]:
        assert len(ax.lines) == 2
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["final", "initial"]
    at_half = np.flatnonzero(data["rho_grid"] == .5).item()
    assert data["d_fs"][at_half] == pytest.approx(164/3)
    fig.canvas.draw()


def test_transport_profiles_selection_raw_units_and_explicit_grid():
    sol = _make_transport_solution(_transport_payload())
    fig, supplied = plt.subplots(1, 2)
    result_fig, axes, data = sol.plot.transport_profiles(
        coefficients=["d_fs", "vpinch_fs"], axes=supplied, rho=[.25, .5],
        effective=False, dimensional=False, log=False, lw=2.5, limits={"d_fs": (1., None)})
    assert result_fig is fig
    np.testing.assert_allclose(data["d_fs"], [10/3, 11/3])
    np.testing.assert_array_equal(data["rho_grid"], [.25, .5])
    assert axes[0].get_ylim()[0] == 1.
    assert axes[0].lines[0].get_linewidth() == 2.5
    assert axes[0].get_yscale() == "linear"
    assert "normalized" in axes[0].get_ylabel()
    fig.canvas.draw()


def test_transport_profiles_automatic_sampling_resolves_band_and_far_ramp():
    sol = _shaped_solution()
    fig, axes, data = sol.plot.transport_profiles(coefficients="d_fs")
    rho = data["rho_grid"]
    assert np.count_nonzero((rho > .98) & (rho < .99)) >= 15
    assert np.count_nonzero((rho > 1.15) & (rho < 1.2)) >= 15
    np.testing.assert_allclose(data["d_fs"][rho == 1.], [.8])
    assert rho[-1] > 1.2
    np.testing.assert_allclose(data["d_fs"][-1], 400.)
    assert sol.transport_1d.rho_grid.size == 4
    _, _, pfr = sol.plot.transport_profiles(coefficients="d_fs", rho=[.94, .95, .99], region="private_flux")
    np.testing.assert_allclose(pfr["d_fs"], np.array([35.92, 10., .1]) * 8)
    fig.canvas.draw()


def test_transport_2d_uses_local_topology_and_physical_log_limits():
    sol = _mesh_solution()
    fig, axes, data = sol.plot.transport_2d(n_levels=8)
    np.testing.assert_allclose(data["d_fs"], np.array([10, 35.92, .1, 50, 10]) * 8)
    assert axes.shape == (2, 3)
    assert not axes.flat[-1].axison
    assert isinstance(axes.flat[0].collections[0].norm, LogNorm)
    assert "m$^2$/s" in axes.flat[0].get_title()
    assert axes.flat[4].collections[0].cmap.name == "RdBu_r"
    assert axes.flat[4].collections[0].norm(0.) == .5
    fig.canvas.draw()


def test_transport_2d_omits_zero_vertices_without_changing_data():
    sol = _mesh_solution()
    sol.raw.transport_1d[0]["params"]["band_diff"][0] = 0.
    fig, ax = plt.subplots()
    result_fig, axes, data = sol.plot.transport_2d(
        coefficients="d_fs", axes=ax, n_levels=8, limits={"d_fs": (1., None)})
    assert result_fig is fig and axes.item() is ax
    assert data["d_fs"][2] == 0.
    assert ax.collections[0].norm.vmin == 1.
    assert isinstance(ax.collections[0].norm, LogNorm)
    fig.canvas.draw()


def test_transport_2d_readable_colorbars_and_linear_scale():
    sol = _mesh_solution()
    fig, axes, _ = sol.plot.transport_2d(coefficients="d_fs", limits={"d_fs": (.08, 3.1)}, n_levels=8)
    colorbar = axes.item().collections[0].colorbar
    np.testing.assert_allclose(colorbar.get_ticks(), [.1, .2, .5, 1, 2])
    assert [tick.get_text() for tick in colorbar.ax.get_yticklabels()] == ["0.1", "0.2", "0.5", "1", "2"]
    fig.canvas.draw()
    fig, axes, _ = sol.plot.transport_2d(
        coefficients=["d_fs", "vpinch_fs"], log=False,
        limits={"d_fs": (.08, 3.1), "vpinch_fs": (-.0981, .0981)}, n_levels=8)
    assert not isinstance(axes.flat[0].collections[0].norm, LogNorm)
    ticks = axes.flat[0].collections[0].colorbar.get_ticks()
    assert 3 <= len(ticks) <= 6 and np.all((ticks >= .08) & (ticks <= 3.1))
    np.testing.assert_allclose(ticks, np.round(ticks, 1))
    np.testing.assert_allclose(axes.flat[1].collections[0].colorbar.get_ticks(), [-.08, -.04, 0, .04, .08])
    fig.canvas.draw()


def test_zero_diffusion_and_disabled_pinch_render_without_log_errors():
    sol = _mesh_solution()
    sol.raw.transport_1d[0]["coefficients"]["d_fs"] = np.zeros(4)
    fig, axes, data = sol.plot.transport_2d(coefficients="d_fs", effective=False, n_levels=8)
    np.testing.assert_array_equal(data["d_fs"], np.zeros(5))
    assert not isinstance(axes.item().collections[0].norm, LogNorm)
    fig.canvas.draw()
    fig, axes, data = sol.plot.transport_profiles(coefficients="d_fs", effective=False)
    assert axes.item().get_yscale() == "linear"
    np.testing.assert_array_equal(data["d_fs"], np.zeros(4))
    fig.canvas.draw()


def test_transport_plotting_reports_missing_data_or_insufficient_axes():
    sol = _make_transport_solution(_transport_payload())
    with pytest.raises(KeyError, match="unavailable"):
        sol.plot.transport_profiles(coefficients="unknown")
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="one axis per"):
        sol.plot.transport_profiles(axes=ax)
    missing = _make_transport_solution()
    with pytest.raises(ValueError, match="rho_grid"):
        missing.plot.transport_profiles()
