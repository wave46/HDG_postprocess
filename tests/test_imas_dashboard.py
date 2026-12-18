from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from hdg_postprocess.imas import dashboard as imas_dashboard


def test_line_density_available_without_feedback(tmp_path):
    with h5py.File(tmp_path / "Sol2D_0001.h5", "w") as data:
        data["mesh/T"] = [[1, 2, 3]]
        data["solution"] = [[1.0]]
        data["simulation_parameters/time/Current_time_seconds"] = [2.0]
        data["simulation_parameters/time/Current_time_step_number"] = [1]
        data["diagnostics/density_chord/full_integral_m-2"] = [1e19]
        data["diagnostics/density_chord/measurement_time_seconds"] = [1.9]
    traces = imas_dashboard.solution_traces(imas_dashboard.SolutionSeries(tmp_path).scan())
    np.testing.assert_array_equal(traces["Line density"][0], [1.9])
    np.testing.assert_array_equal(traces["Line density"][1], [1e19])


def test_prescribed_transport_dashboard_uses_sampled_plasma_profiles():
    import matplotlib.pyplot as plt

    def average(field, rho, *, width):
        assert field == "n"
        return np.full_like(rho, 1e19)

    def transport_profiles(*, coefficients, axes, **kwargs):
        assert coefficients == ["d_fs"]
        axes[0].plot([0., 1.], [2., 4.], **kwargs)

    solution = SimpleNamespace(
        transport_1d=SimpleNamespace(available=True, U_fs=None, Q_rad_fs=None, shell_weight=None),
        metadata=SimpleNamespace(indices=SimpleNamespace(physical={b"rho": 0})),
        flux_surface=SimpleNamespace(average=average),
        plot=SimpleNamespace(transport_profiles=transport_profiles),
    )
    figure = imas_dashboard._snapshot_profiles(0., (), solution, ["n", "d_fs"])
    try:
        np.testing.assert_array_equal(figure.axes[0].lines[0].get_ydata(), np.full(48, 1e19))
        np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), [2., 4.])
    finally:
        plt.close(figure)


def test_legacy_mouse_messages_still_select_dashboard_time(monkeypatch):
    pytest.importorskip("ipympl")
    monkeypatch.setattr(imas_dashboard, "frame_figures", lambda *args, **kwargs: ())
    time = np.array([0.0, 1.0])
    dashboard = imas_dashboard.time_dashboard(
        SimpleNamespace(time=time), traces={"Density": (time, [1.0, 2.0])},
    )
    controls, _, canvas, _ = dashboard.children
    slider = controls.children[0]
    modifiers = []
    canvas.mpl_connect("motion_notify_event", lambda event: modifiers.append(event.modifiers))
    canvas.draw()
    x, y = canvas.figure.axes[0].transData.transform((1.0, 1.5))
    pointer = {"x": x, "y": canvas.get_renderer().height - y, "button": 0}
    try:
        # Replay older widget messages through the same handler used by VS Code.
        canvas._handle_message(None, {**pointer, "type": "figure_enter"}, [])
        canvas._handle_message(None, {**pointer, "type": "motion_notify"}, [])
        canvas._handle_message(None, {**pointer, "type": "motion_notify", "modifiers": ["shift"]}, [])
        canvas._handle_message(None, {**pointer, "type": "scroll", "step": 1}, [])
        canvas._handle_message(None, {**pointer, "type": "button_press"}, [])
        assert modifiers == [frozenset(), frozenset({"shift"})]
        assert slider.value == 1
    finally:
        canvas.close()
        dashboard.close()


def test_replay_preserves_trace_samples_between_retained_solutions(monkeypatch, tmp_path):
    pytest.importorskip("ipympl")
    first, last = tmp_path / "Sol2D_0000.h5", tmp_path / "Sol2D_0002.h5"
    snapshots = [(10.0, first, {}), (12.0, last, {})]
    monkeypatch.setattr(imas_dashboard.SolutionSeries, "scan", lambda _: snapshots)
    rendered = []

    def frames(seconds, *args, solution_path, **kwargs):
        rendered.append((seconds, solution_path))
        return ()

    monkeypatch.setattr(imas_dashboard, "frame_figures", frames)
    times = np.arange(10.0, 13.0)
    rows = [(time, None, {"Puff": rate, "Feedback time": clock})
            for time, rate, clock in zip(times, [2.0, 3.0, 4.0], [np.nan, 10.0, 11.0])]
    signals = imas_dashboard.solution_traces(rows)
    dashboard = imas_dashboard.time_dashboard(
        SimpleNamespace(time=times), solution_directory=tmp_path, replay_traces=signals,
    )
    controls, _, canvas, _ = dashboard.children
    try:
        puff = canvas.figure.axes[1].lines[0]
        np.testing.assert_array_equal(puff.get_xdata(), [10.0, 11.0, 12.0])
        np.testing.assert_array_equal(puff.get_ydata(), [3.0, 4.0, 4.0])
        assert rendered == [(12.0, last)]
        controls.children[0].value = 0
        assert rendered[-1] == (10.0, first)
    finally:
        canvas.close()
        dashboard.close()
