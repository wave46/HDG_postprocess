"""Physical-window checks for the shared Eich profile fitter."""
import numpy as np
import pytest

from hdg_postprocess.routines.eich import (
    eich_parallel_profile, fit_parallel_eich, fit_parallel_eich_auto,
)


@pytest.mark.parametrize("shoulder", [False, True])
def test_automatic_eich_recovers_main_lobe_width(shoulder):
    x = np.linspace(-6., 20., 1601)
    q = eich_parallel_profile(x, 100., 3., .8, .5, .02)
    if shoulder:
        q += 40*np.exp(-((x-12)/1.5)**2)
    fit, grid, predicted = fit_parallel_eich(x, q, "auto")
    assert fit["status"] == "ok" and fit["window_status"] == "stable"
    np.testing.assert_allclose([fit["lambda_q_mm"], fit["S_mm"]], [3., .8], rtol=.01)
    assert fit["requested_window_mm"][0] == -5.
    assert fit["endpoint_fraction"] == .70
    assert [trial["fraction"] for trial in fit["trials"]] == [.75, .70, .65]
    assert grid.shape == predicted.shape == (400,)
    if shoulder:
        assert fit["requested_window_mm"][1] < fit["upturn_mm"] < 12.


def test_shoulder_before_required_decay_rejects_without_late_fallback():
    x = np.linspace(-6., 20., 1601)
    q = eich_parallel_profile(x, 100., 3., .8, .5, .02)
    q += 60*np.exp(-((x-5)/1.5)**2)
    fit, grid, predicted = fit_parallel_eich(x, q, "auto")
    assert "70% crossing not reached" in fit["status"]
    assert np.isnan(fit["lambda_q_mm"]) and np.isnan(fit["S_mm"])
    assert grid.size == predicted.size == 0


def test_auto_is_independent_of_amplitude_order_and_duplicate_samples():
    x = np.linspace(-6., 20., 1601)
    q = eich_parallel_profile(x, 100., 3., .8, .5, .02)
    first, _, _ = fit_parallel_eich(x, q, "auto")
    altered_x = np.r_[x[::-1], x[::10], np.nan]
    altered_q = np.r_[q[::-1], q[::10], np.nan]*.03
    other, _, _ = fit_parallel_eich(altered_x, altered_q, "auto")
    np.testing.assert_allclose(other["requested_window_mm"], first["requested_window_mm"])
    np.testing.assert_allclose([other["lambda_q_mm"], other["S_mm"]],
                               [first["lambda_q_mm"], first["S_mm"]], rtol=1e-5)


def test_manual_window_retains_its_request():
    x = np.linspace(-6., 20., 1601)
    q = eich_parallel_profile(x, 100., 3., .8, .5, .02)
    fit, _, _ = fit_parallel_eich(x, q, (-5., 10.))
    assert fit["requested_window_mm"] == [-5., 10.]
    np.testing.assert_allclose([fit["lambda_q_mm"], fit["S_mm"]], [3., .8], rtol=.01)


def test_unresolved_profile_has_no_automatic_width():
    fit, grid, predicted = fit_parallel_eich([], [], "auto")
    assert fit["status"] != "ok" and np.isnan(fit["lambda_q_mm"])
    assert grid.size == predicted.size == 0


@pytest.mark.parametrize("fraction", [.70, .60, .50])
def test_configurable_endpoint_recovers_width_and_moves_window(fraction):
    x = np.linspace(-6., 20., 1601)
    q = eich_parallel_profile(x, 100., 3., .8, .5, .02)
    q += 40*np.exp(-((x-12)/1.5)**2)
    fit, _, _ = fit_parallel_eich(x, q, "auto", endpoint_fraction=fraction)
    direct, _, _ = fit_parallel_eich_auto(x, q, endpoint_fraction=fraction)
    assert fit["status"] == "ok" and fit["endpoint_fraction"] == fraction
    np.testing.assert_allclose([fit["lambda_q_mm"], fit["S_mm"]], [3., .8], rtol=.01)
    np.testing.assert_allclose([trial["fraction"] for trial in fit["trials"]],
                               [fraction+.05, fraction, fraction-.05])
    assert fit["requested_window_mm"] == direct["requested_window_mm"]
    default, _, _ = fit_parallel_eich(x, q, "auto")
    assert fit["requested_window_mm"][1] >= default["requested_window_mm"][1]
    assert fit["requested_window_mm"][1] < fit["upturn_mm"] < 12.


@pytest.mark.parametrize("fraction", [.70, .60, .50])
def test_configured_crossing_still_stops_before_shoulder(fraction):
    x = np.linspace(-6., 20., 1601)
    q = eich_parallel_profile(x, 100., 3., .8, .5, .02)
    q += 60*np.exp(-((x-5)/1.5)**2)
    fit, grid, _ = fit_parallel_eich(x, q, "auto", endpoint_fraction=fraction)
    assert f"{fraction:.0%} crossing not reached" in fit["status"]
    assert fit["endpoint_fraction"] == fraction
    assert np.isnan(fit["lambda_q_mm"]) and grid.size == 0


@pytest.mark.parametrize("fraction", [0., .05, .95, 1., np.nan, np.inf])
def test_invalid_endpoint_fraction_is_rejected_even_for_empty_data(fraction):
    with pytest.raises(ValueError, match="endpoint_fraction"):
        fit_parallel_eich([], [], "auto", endpoint_fraction=fraction)


def test_manual_window_does_not_depend_on_automatic_endpoint():
    x = np.linspace(-6., 20., 1601)
    q = eich_parallel_profile(x, 100., 3., .8, .5, .02)
    default, _, _ = fit_parallel_eich(x, q, (-5., 10.))
    changed, _, _ = fit_parallel_eich(x, q, (-5., 10.), endpoint_fraction=.50)
    assert changed == default
