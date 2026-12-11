"""Round 7 of the sensor maps, the Qt-free half: MNE's average head placed by
anatomy under EEG electrodes and inside a MEG helmet (``viz.headmodel``),
the scene built on it, the field faded beyond the sensors, and a stretch of
the signal for the sensor map (``traces.stretch``)."""

from __future__ import annotations

import numpy as np
import pytest

mne = pytest.importorskip("mne")

from bidsmgr.viz import headmodel as hm  # noqa: E402
from bidsmgr.viz.meeg3d import FieldSpread, build_scene  # noqa: E402
from bidsmgr.viz.scene import Scene, SensorView  # noqa: E402


def _cap(montage: str = "standard_1020", names=None, *, turn_deg: float = 0.0,
         scale: float = 1.0, shift=(0.0, 0.0, 0.0)):
    """A cap of MNE's montage in its head frame, turned about z, scaled and
    moved: (names, positions, fiducials) as a recording would hold them."""
    pos, marks = hm.montage(montage)
    names = [n for n in (names or pos) if n in pos]
    a = np.radians(turn_deg)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    e = (np.asarray([pos[n] for n in names]) * scale) @ r.T + np.asarray(shift)
    f = {k: (v * scale) @ r.T + np.asarray(shift) for k, v in marks.items()}
    return names, e, f


# -- the head ----------------------------------------------------------------------


def test_the_average_head_is_closed_under_its_neck() -> None:
    rr, tris = hm.average_head()
    assert len(rr) > 1500 and tris.max() < len(rr)
    # The cap under the neck has vertices of its own (a sharp edge in the
    # lighting): closed by position, not by index.
    _same, index = np.unique(np.round(rr, 9), axis=0, return_inverse=True)
    t = np.asarray(index).reshape(-1)[tris]
    edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _u, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 2).all(), "every edge shared by two triangles: a closed surface"
    assert rr[:, 2].min() > -0.13, "cut under the neck"
    fine, ftris = hm.average_head(fine=True)
    assert len(ftris) == 4 * len(tris)


def test_a_cap_with_fiducials_is_placed_by_them() -> None:
    names, e, marks = _cap(scale=0.95)
    placement, why = hm.place_eeg(names, e, marks)
    assert why == "" and placement.how == "fiducials"
    # fsaverage's fiducials land on the recording's.
    fs = hm.fsaverage_marks()
    for k in ("NAS", "LPA", "RPA"):
        assert np.allclose(placement.apply(fs[k])[0, :2], marks[k][:2], atol=1e-6)
    d = placement.distances * 1000
    assert np.median(d) < 8, "the electrodes near its scalp"
    on = np.linalg.norm(placement.drawn - placement.shift, axis=1)
    assert (np.abs(hm.surface_distances(placement.drawn, placement.vertices,
                                        placement.triangles) - hm.ABOVE_SCALP) < 0.0015).mean() \
        > 0.9 and on.min() > 0.03, "drawn on the scalp"
    assert "fiducials" in hm.placed_words(placement)


def test_a_turned_cap_without_fiducials_is_placed_by_its_names() -> None:
    names, e, _marks = _cap(turn_deg=25.0, shift=(0.0, 0.01, 0.02))
    placement, why = hm.place_eeg(names, e, {})
    assert why == "" and placement.how == "10-20 names"
    assert np.median(placement.distances) < 0.012


def test_a_bank_named_cap_is_placed_by_its_layout_never_by_its_names() -> None:
    names, e, _marks = _cap("biosemi128")
    assert hm.bank_named(names) and not hm.bank_named(["Fp1", "C3", "A1", "A2"])
    placement, why = hm.place_eeg(names, e, {})
    assert why == "" and "biosemi128" in placement.how
    assert placement.on_sphere, "MNE's BioSemi template lies on a sphere"


def test_referenced_names_are_placed_at_their_electrode() -> None:
    names, e, _marks = _cap(names=["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1",
                                   "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"])
    referenced = [f"{n}-M2" for n in names]
    placement, why = hm.place_eeg(referenced, e, {})
    assert why == "" and placement.how == "10-20 names"


def test_a_cap_nothing_places_gets_no_head_and_says_why() -> None:
    rng = np.random.default_rng(0)
    names = [f"X{k:02d}" for k in range(20)]
    e = rng.normal(0, 0.05, (20, 3))
    placement, why = hm.place_eeg(names, e, {})
    assert placement is None and why == "unknown"
    assert "no landmarks" in hm.alone_words(why, 20)
    placement, why = hm.place_eeg(["Cz", "Pz"], e[:2], {})
    assert placement is None and why == "few" and "2 placed" in hm.alone_words(why, 2)


def test_fiducials_of_a_sphere_are_not_believed() -> None:
    names, e, _marks = _cap()
    r = float(np.median(np.linalg.norm(e, axis=1)))
    sphere = {"NAS": np.array([0, r, 0.0]), "LPA": np.array([-r, 0, 0.0]),
              "RPA": np.array([r, 0, 0.0])}
    assert hm.sphere_fiducials(sphere)
    placement, _why = hm.place_eeg(names, e, sphere)
    assert placement is not None and placement.how == "10-20 names"
    assert "not used" in placement.note


def test_an_electrode_off_the_head_stays_where_it_was_recorded() -> None:
    names, e, marks = _cap()
    names = names + ["ECG"]
    e = np.vstack([e, [0.0, 0.05, -0.25]])
    placement, _why = hm.place_eeg(names, e, marks)
    assert placement.off_scalp == ["ECG"]
    assert np.allclose(placement.drawn[-1], e[-1])
    assert "ECG lies" in hm.placed_words(placement)


def test_a_meg_head_by_fiducials_and_head_points() -> None:
    names, e, marks = _cap(scale=0.92)
    placement = hm.place_meg(marks, e)
    assert placement.how == "fiducials"
    assert np.allclose(placement.apply(hm.fsaverage_marks()["NAS"])[0, :2], marks["NAS"][:2],
                       atol=1e-6)
    bare = hm.place_meg({}, np.zeros((0, 3)))
    assert bare.how == "average size" and np.allclose(np.diag(bare.matrix),
                                                       0.92 * hm.HEAD_MARGIN)


# -- the scene ----------------------------------------------------------------------


def _eeg_geometry(montage="standard_1020", marks=True, n=None):
    from bidsmgr.viz.data.sensors import Sensor, SensorGeometry

    names, e, f = _cap(montage)
    names, e = names[:n], e[:n]
    z = np.zeros(3)
    sensors = tuple(Sensor(name=nm, kind="eeg", coil_type=1, position=p, normal=z, group=k)
                    for k, (nm, p) in enumerate(zip(names, e)))
    return SensorGeometry("head", sensors, landmarks=f if marks else {})


def test_the_scene_puts_the_electrodes_on_the_average_scalp_or_where_recorded() -> None:
    g = _eeg_geometry()
    on = build_scene(g, "eeg")
    off = build_scene(g, "eeg", on_scalp=False)
    assert on.head.kind == "average" and on.head_note.startswith("The average head")
    assert len(on.moved) == len(on.sensors.names) and on.head_centre is not None
    recorded = np.asarray([s.position for s in g.sensors])
    assert np.allclose(off.sensors.positions, recorded), "where recorded"
    assert not np.allclose(on.sensors.positions, recorded), "on the scalp"


def test_without_anatomy_the_electrodes_sit_on_a_surface_through_them() -> None:
    from bidsmgr.viz.data.sensors import Sensor, SensorGeometry

    rng = np.random.default_rng(1)
    d = rng.normal(0, 1, (40, 3))
    d[:, 2] = np.abs(d[:, 2])
    p = 0.09 * d / np.linalg.norm(d, axis=1, keepdims=True)
    z = np.zeros(3)
    g = SensorGeometry("head", tuple(Sensor(name=f"X{k}", kind="eeg", coil_type=1, position=q,
                                            normal=z, group=k) for k, q in enumerate(p)))
    scene = build_scene(g, "eeg")
    assert scene.head is not None and scene.head.kind == "head"
    assert scene.head_note.startswith("No average head") and "smooth surface" in \
        scene.head_note


def test_the_field_fades_beyond_the_electrodes() -> None:
    g = _eeg_geometry()
    scene = build_scene(g, "eeg")
    spread = FieldSpread(scene.head, scene.item_positions, scene.head_centre)
    assert spread.reach.max() == pytest.approx(1.0)
    v = scene.head.vertices
    face = v[(v[:, 1] > 0.07) & (v[:, 2] < -0.01)]
    assert len(face)
    faces = spread.reach[(v[:, 1] > 0.07) & (v[:, 2] < -0.01)]
    assert faces.mean() < 0.2, "the face is not painted"
    top = spread.reach[v[:, 2] > 0.08]
    assert top.mean() > 0.9, "the cap is"


def test_the_sensor_map_defaults_colour_eeg_on_the_electrodes() -> None:
    view = SensorView()
    assert view.colour_eeg == "sensors" and view.colour_meg == "both" and view.on_scalp
    assert "field" not in SensorView.model_fields


# -- a stretch -------------------------------------------------------------------


def test_a_stretch_is_kept_in_order_within_the_recording(tmp_path) -> None:
    from bidsmgr.viz.data.signal import open_meeg
    from bidsmgr.viz.scene import SignalLayer, SourceRef
    from bidsmgr.viz.store import SceneStore
    from tests.fixtures.signals import write_fif

    path = write_fif(tmp_path)
    src = open_meeg(path)
    store = SceneStore(Scene())
    store.sources["s"] = src
    store.scene.sources = {"s": SourceRef(id="s", path=str(path), kind="signal")}
    store.scene.layers = [SignalLayer(id="sig", source="s", name=path.name)]
    tr = store.scene.traces
    first = float(src.start_time)
    store.run("traces.stretch", start=first + 2.0, end=first + 1.5)
    assert tr.stretch == pytest.approx((first + 1.5, first + 2.0))
    assert tr.sensors_value == "stretch_mean", "the map turns to the stretch's mean"
    store.run("traces.sensors", show="stretch_rms")
    store.run("traces.stretch", start=first - 5.0, end=first + 0.5)
    assert tr.stretch[0] == pytest.approx(first), "kept within the recording"
    assert tr.sensors_value == "stretch_rms", "a value of the stretch chosen stays"
    store.run("traces.stretch", start=first + 1.0, end=first + 1.001)
    assert tr.stretch is None and tr.sensors_value == "signal", "a click is no stretch"


def test_a_stretch_measures_its_mean_and_rms() -> None:
    from bidsmgr.gui.viz.panels.sensor_map import stretch_values

    times = np.linspace(0.0, 1.0, 101)
    data = np.vstack([np.sin(2 * np.pi * 5 * times), np.full(101, 2.0)])
    mean = stretch_values(times, data, 0.0, 1.0, "mean")
    rms = stretch_values(times, data, 0.0, 1.0, "rms")
    assert abs(mean[0]) < 0.02 and mean[1] == pytest.approx(2.0)
    assert rms[0] == pytest.approx(np.sqrt(0.5), abs=0.02) and rms[1] == pytest.approx(2.0)
    assert stretch_values(times, data, 2.0, 3.0, "mean") is None


def test_the_stretch_measures_are_offered_and_explained() -> None:
    from bidsmgr.qc.explain import lookup
    from bidsmgr.viz import inputmap
    from bidsmgr.viz.compute import topomap

    assert {"stretch_mean", "stretch_rms"} <= set(topomap.LIVE)
    assert topomap.BY_KEY["stretch_mean"].signed and not topomap.BY_KEY["stretch_rms"].signed
    for key in ("map.stretch_mean", "map.stretch_rms"):
        assert lookup(key) is not None and lookup(key).short
    assert inputmap.binding("traces", "shift+left") == "stretch"
    assert "stretch" in inputmap.TRACES_DRAG_TOOLS
