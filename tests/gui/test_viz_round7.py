"""Round 7 of the sensor maps in the real signal viewer: a stretch of the
signal chosen on the traces and mapped (its mean, its RMS), and the 3-D
view's average head with the values coloured on the electrodes, the head or
both (those need a GPU: run with the native platform, as
``test_meeg3d_gpu.py``)."""

from __future__ import annotations

import pytest

pytest.importorskip("pyqtgraph")
mne = pytest.importorskip("mne")

from PyQt6.QtCore import QPointF, Qt  # noqa: E402

from .test_sensor_map import NAMES, _loaded, _write  # noqa: E402


@pytest.fixture
def placed(tmp_path):
    return _write(tmp_path / "sub-01_task-rest_eeg.fif", NAMES, True)


class _Drag:
    """A pyqtgraph drag as the traces' viewbox hands it over."""

    def __init__(self, vb, t0: float, t1: float, phase: str, shift: bool = True) -> None:
        y = vb.viewRange()[1][0] + 0.5 * (vb.viewRange()[1][1] - vb.viewRange()[1][0])
        self._down = vb.mapViewToScene(QPointF(t0, y))
        self._now = vb.mapViewToScene(QPointF(t1, y))
        self._phase = phase
        self._mods = Qt.KeyboardModifier.ShiftModifier if shift else \
            Qt.KeyboardModifier.NoModifier
        self.accepted = False

    def button(self):
        return Qt.MouseButton.LeftButton

    def modifiers(self):
        return self._mods

    def isStart(self):  # noqa: N802
        return self._phase == "start"

    def isFinish(self):  # noqa: N802
        return self._phase == "finish"

    def scenePos(self):  # noqa: N802
        return self._now

    def buttonDownScenePos(self):  # noqa: N802
        return self._down

    def pos(self):
        return self._now

    def buttonDownPos(self):  # noqa: N802
        return self._down

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.accepted = False


def _traces(viewer):
    return viewer.canvases("traces")[0]


def test_a_shift_drag_chooses_a_stretch_and_the_map_opens_on_its_mean(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    traces = _traces(viewer)
    src = viewer.presenter.source
    first = float(src.start_time)
    assert not viewer.scene.traces.sensors
    vb = traces._vb
    for phase, t in (("start", first + 2.2), ("move", first + 2.6), ("finish", first + 3.0)):
        traces._on_drag(_Drag(vb, first + 2.0, t, phase))
    viewer.qstore.flush()
    tr = viewer.scene.traces
    assert tr.stretch == pytest.approx((first + 2.0, first + 3.0), abs=0.02)
    assert tr.sensors and tr.sensors_value == "stretch_mean", "the map opens on its mean"
    band = traces.stretch_band()
    assert band is not None and band.getRegion() == pytest.approx(tr.stretch, abs=1e-6)
    canvas = viewer.presenter.sensor_panel.canvas
    qtbot.waitUntil(lambda: bool(canvas.scales) and "mean over" in canvas.caption,
                    timeout=20_000)
    assert "1.000 s" in canvas.caption
    # A plain drag still scrubs: no new stretch.
    t0 = tr.t0
    for phase in ("start", "finish"):
        traces._on_drag(_Drag(vb, first + 4.0, first + 3.0, phase, shift=False))
    viewer.qstore.flush()
    assert tr.stretch == pytest.approx((first + 2.0, first + 3.0), abs=0.02)
    assert tr.t0 != t0 or tr.t0 == 0.0


def test_the_band_moves_the_stretch_and_the_rms_is_unsigned(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    first = float(viewer.presenter.source.start_time)
    viewer.run("traces.stretch", start=first + 1.0, end=first + 2.0)
    viewer.qstore.flush()
    band = _traces(viewer).stretch_band()
    band.setRegion((first + 3.0, first + 4.5))
    band.sigRegionChangeFinished.emit(band)
    viewer.qstore.flush()
    assert viewer.scene.traces.stretch == pytest.approx((first + 3.0, first + 4.5))
    viewer.run("traces.sensors", show="stretch_rms")
    viewer.qstore.flush()
    canvas = viewer.presenter.sensor_panel.canvas
    qtbot.waitUntil(lambda: bool(canvas.scales) and "RMS over" in canvas.caption,
                    timeout=20_000)
    values = [v for v in canvas.channel_values.values()] or list(canvas.values)
    assert min(values) >= 0, "a root mean square is never negative"
    scale = canvas.scales[0]
    assert scale.lo >= 0, "on an unsigned scale"


def test_clearing_the_stretch_goes_back_to_the_cursor(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    first = float(viewer.presenter.source.start_time)
    viewer.run("traces.stretch", start=first + 1.0, end=first + 2.0)
    viewer.qstore.flush()
    panel = viewer.presenter.sensor_panel
    panel._fill_value_menu()
    texts = [a.text() for a in panel.value_menu.actions()]
    assert "Mean over the stretch" in texts and "RMS over the stretch" in texts
    clear = next(a for a in panel.value_menu.actions() if a.text().startswith("Clear the "
                                                                              "stretch"))
    clear.trigger()
    viewer.qstore.flush()
    tr = viewer.scene.traces
    assert tr.stretch is None and tr.sensors_value == "signal"
    assert _traces(viewer).stretch_band() is None
    panel._fill_value_menu()
    mean = next(a for a in panel.value_menu.actions() if a.text() == "Mean over the stretch")
    assert not mean.isEnabled() and "Shift+drag" in mean.toolTip()


@pytest.fixture
def gpu(qapp):
    from bidsmgr.gui.viz.canvases.render import gpu_available

    if not gpu_available():
        pytest.skip("no OpenGL 3.3 core context on real hardware here")


def test_the_average_head_and_where_the_values_are_coloured(qtbot, placed, gpu):
    viewer = _loaded(qtbot, placed)
    viewer.run("traces.sensors", value=True)
    viewer.run("traces.sensor_view", layout="3d")
    viewer.qstore.flush()
    panel = viewer.presenter.sensor_panel
    view = panel.view3d
    qtbot.waitUntil(lambda: view is not None and view.scene is not None, timeout=20_000)
    scene = panel._scene_now()
    assert scene.head.kind == "average" and "fiducials" in scene.head_note
    assert view.surface_colours is None and not view.sensor_rims, "on the electrodes"
    viewer.run("traces.sensor_view", colour_eeg="both")
    viewer.qstore.flush()
    qtbot.waitUntil(lambda: view.surface_colours is not None, timeout=10_000)
    assert view.sensor_rims and view.sensor_scale == 1.0
    viewer.run("traces.sensor_view", colour_eeg="surface")
    viewer.qstore.flush()
    assert view.surface_colours is not None and not view.sensor_rims
    assert view.sensor_scale < 1.0, "small plain electrodes"
    text = panel._describe_sensor("Cz")
    assert "EEG electrode" in text and "onto the average scalp" in text
    viewer.run("traces.sensor_view", on_scalp=False)
    viewer.qstore.flush()
    assert "drawn where it was recorded" in panel._describe_sensor("Cz")
    panel._fill_display_menu()
    titles = [a.text() for a in panel.display_menu.actions()]
    assert "Colour the values" in titles and "Electrodes on the scalp" in titles
