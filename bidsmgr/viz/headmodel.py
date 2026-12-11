"""The average head under a recording's sensors (round 7 of the sensor maps).

fsaverage's head (MNE's average head, shipped inside MNE: nothing is
downloaded) drawn under EEG electrodes, and inside a MEG helmet when no T1w
is placed, as MEEGqc's report draws it (its ``report/head_place.py``,
M3.3c2m; worked out again here, nothing imported). It is placed by ANATOMY,
never slid until the electrodes touch it (a cap so slid sat with its lowest
ring at the eyes), in this order:

* **Fiducials** (:func:`place_by_fiducials`): the recording's nasion and
  ears define its head frame as fsaverage's define fsaverage's, so
  fsaverage's go on the recording's exactly (a scale across and one front to
  back, with the small shift and shear a nasion not straight in front of the
  ears' middle asks for); up, the mean of the two, adjusted only within
  :data:`FIDUCIAL_RESIDUAL` so the electrodes (or a MEG recording's head
  points) reach the scalp. Fiducials that the electrodes' own 10-20 names
  contradict (an EEGLAB sphere's) are not believed.
* **Names** (:func:`place_by_names`): an electrode with a 10-05 name has its
  place on fsaverage (MNE's ``standard_1005`` lies on its scalp); an
  electrode of a cap numbered by banks (BioSemi A1 to D32, EGI E1 to E129)
  has its cap's place (MNE's template of that cap: a spherical one carried
  onto fsaverage by a thin-plate warp). The cap is turned, moved and scaled
  along each axis onto those places, never warped.
* Otherwise no head: the electrodes alone, and the view says why
  (:data:`WHY_ALONE`).

Each EEG electrode can then be drawn on the scalp (:func:`on_scalp`, along
the line from the head's centre, :data:`ABOVE_SCALP` above it), its distance
before kept; one farther than :data:`OFF_SCALP` is not on the head (an ECG
electrode, an EOG pair) and stays where it was recorded.

Qt-free.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

#: Each electrode's centre this far above the drawn scalp (m): half a 4 mm
#: sphere, so three quarters of it show on the head.
ABOVE_SCALP = 0.002
#: The fewest electrodes a head is placed under, and the fewest with a place
#: of their own (a 10-05 name, or a cap's) that place it by names.
MIN_ELECTRODES = 8
MIN_ANCHORS = 8
#: How far the height's scale may move from the mean of the two the
#: fiducials give (a share), so the electrodes reach the scalp.
FIDUCIAL_RESIDUAL = 0.10
#: The scales a cap placed by names may take against fsaverage (a child's
#: head to a large adult's).
SCALE_BOUNDS = (0.8, 1.25)
#: A cap is placed by names only when its electrodes sit this close to their
#: places (the median, m); fiducials are believed only when, placed by them,
#: the electrodes with a place sit within :data:`FIDUCIALS_LIMIT` of it.
NAMES_LIMIT = 0.015
FIDUCIALS_LIMIT = 0.02
#: A nasion this close to as far from the ears' middle as each ear lies on
#: one circle with them: a spherical template's landmarks, not a head's (a
#: head's nasion is 0.58 to 0.78 of the ears' distance away from their
#: middle).
SPHERE_FIDUCIALS = 0.52
#: Electrodes whose distances to their sphere's centre spread less than this
#: share of its radius lie on a sphere: a template's cap, not one measured.
ON_A_SPHERE = 0.005
#: An electrode farther than this from the placed scalp (m) is not on the
#: head (an ECG electrode on the chest, EOG off the head).
OFF_SCALP = 0.030
#: Where fsaverage's head is cut under its neck (m, MNE's head frame): the
#: plane through these two points, level from side to side, so the head ends
#: on a straight, closed cut (fsaverage's own surface ends in a few large,
#: uneven triangles).
NECK_CUT = ((0.0, -0.085, -0.078), (0.0, 0.025, -0.112))
#: fsaverage's landmarks in MNE's head frame: the distance between its ears
#: and from their middle to its nasion (m).
FSAVERAGE_EARS = 0.1650
FSAVERAGE_NOSE = 0.1140
#: A MEG recording's average head with no fiducials is drawn this much
#: smaller than the head shape it is scaled to, so it never reaches the
#: sensors.
HEAD_MARGIN = 0.96
#: Why a recording's electrodes are drawn without a head (``place_eeg``'s
#: reasons).
WHY_ALONE = {
    "few": "The electrodes alone: {n} placed electrodes are too few to place the average "
           "head under them.",
    "unknown": "The electrodes alone: the recording gives no landmarks (nasion and ears), "
               "its electrodes have no 10-20 names and its cap is not one whose layout MNE "
               "ships, so where it sits on a head is not known.",
    "misfit": "The electrodes alone: they do not sit where their 10-20 names place them on "
              "a head, so where the cap sits on a head is not known.",
    "custom": "The electrodes alone: they are not where the layout MNE ships under their "
              "names puts them (a cap of its own layout), and the recording gives no "
              "landmarks, so where the cap sits on a head is not known.",
}


# -- fsaverage ---------------------------------------------------------------------


def _mne_data() -> str:
    import mne

    return os.path.join(os.path.dirname(mne.__file__), "data")


@lru_cache(maxsize=1)
def _fsaverage_head() -> tuple[np.ndarray, np.ndarray]:
    """fsaverage's head surface in MNE's head frame, as MNE ships it."""
    import mne

    folder = os.path.join(_mne_data(), "fsaverage")
    surf = mne.read_bem_surfaces(os.path.join(folder, "fsaverage-head.fif"), verbose=False)[0]
    trans = mne.read_trans(os.path.join(folder, "fsaverage-trans.fif"))
    head_mri = np.asarray(trans["trans"], dtype=float)
    mri_head = np.linalg.inv(head_mri) if trans["from"] == 4 else head_mri
    rr = np.asarray(surf["rr"], dtype=float)
    return rr @ mri_head[:3, :3].T + mri_head[:3, 3], np.asarray(surf["tris"], dtype=int)


@lru_cache(maxsize=2)
def _cut_head(fine: bool) -> tuple[np.ndarray, np.ndarray]:
    rr, tris = _fsaverage_head()
    a, b = (np.asarray(x, dtype=float) for x in NECK_CUT)
    up = np.cross((1.0, 0.0, 0.0), b - a)
    rr, tris = cut_surface(rr, tris, a, up if up[2] > 0 else -up)
    return subdivided(rr, tris) if fine else (rr, tris)


def average_head(fine: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """fsaverage's head in MNE's head frame, cut under its neck: vertices (m)
    and triangles (copies). ``fine``: each triangle in four (for a field
    painted on it: its colours are given per vertex)."""
    rr, tris = _cut_head(bool(fine))
    return rr.copy(), tris.copy()


def cut_surface(rr, tris, point, normal) -> tuple[np.ndarray, np.ndarray]:
    """A closed surface cut by the plane through ``point`` across ``normal``:
    the part on the normal's side kept, each triangle the plane crosses cut
    along it, the opening closed by a flat cap with vertices of its own (so
    the lighting keeps the edge sharp)."""
    rr = np.asarray(rr, dtype=float)
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    side = (rr - np.asarray(point, dtype=float)) @ normal
    side[np.abs(side) < 1e-12] = 1e-12
    verts, cut_at = [*rr], {}

    def on_plane(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in cut_at:
            verts.append(rr[i] + side[i] / (side[i] - side[j]) * (rr[j] - rr[i]))
            cut_at[key] = len(verts) - 1
        return cut_at[key]

    kept: list = []
    for tri in np.asarray(tris, dtype=int):
        inside = side[tri] > 0
        n = int(inside.sum())
        if n == 3:
            kept.append(list(tri))
            continue
        if n == 0:
            continue
        k = int(np.flatnonzero(inside if n == 1 else ~inside)[0])     # alone on its side
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        ab, ac = on_plane(a, b), on_plane(a, c)
        kept += [[a, ab, ac]] if n == 1 else [[ab, b, c], [ab, c, ac]]
    return _capped(np.asarray(verts), np.asarray(kept, dtype=int))


def _capped(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unused vertices dropped and the opening closed by a fan from its
    middle over each edge met once, turned against the surface's own."""
    edges: dict = {}
    for t in tris:
        for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(i, j), max(i, j))
            edges[key] = edges.get(key, 0) + 1
    rim = [(j, i) for t in tris for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
           if edges[(min(i, j), max(i, j))] == 1]
    used = np.unique(tris)
    index = np.full(len(verts), -1)
    index[used] = np.arange(len(used))
    out_v, out_t = [verts[used]], [index[tris]]
    if rim:
        ring = np.unique(np.asarray(rim))
        copy = {v: len(used) + k for k, v in enumerate(ring)}
        middle = len(used) + len(ring)
        out_v += [verts[ring], verts[ring].mean(axis=0, keepdims=True)]
        out_t.append(np.asarray([[copy[i], copy[j], middle] for i, j in rim]))
    return np.vstack(out_v), np.vstack(out_t)


def subdivided(rr, tris) -> tuple[np.ndarray, np.ndarray]:
    """Each triangle split in four at its edges' middles (the shape kept, each
    middle shared by the edge's two triangles)."""
    rr, tris = np.asarray(rr, dtype=float), np.asarray(tris, dtype=int)
    edges, which = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]],
                                                tris[:, [2, 0]]]), axis=1),
                             axis=0, return_inverse=True)
    ab, bc, ca = len(rr) + np.asarray(which).reshape(3, -1)
    a, b, c = tris.T
    out = np.vstack([np.c_[a, ab, ca], np.c_[b, bc, ab], np.c_[c, ca, bc], np.c_[ab, bc, ca]])
    return np.vstack([rr, rr[edges].mean(axis=1)]), out


# -- caps and their places on fsaverage -----------------------------------------------


@lru_cache(maxsize=1)
def caps() -> tuple[str, ...]:
    """Every montage MNE ships (a newer MNE's too)."""
    import mne

    return tuple(mne.channels.get_builtin_montages())


@lru_cache(maxsize=None)
def montage(name: str) -> tuple[dict, dict]:
    """MNE's montage ``name`` in the head frame its fiducials define:
    (positions by name, the fiducials NAS, LPA, RPA), m."""
    import warnings

    import mne
    from mne.channels.montage import transform_to_head

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pos = transform_to_head(mne.channels.make_standard_montage(name)).get_positions()
    marks = {"NAS": pos["nasion"], "LPA": pos["lpa"], "RPA": pos["rpa"]}
    return ({k: np.asarray(v, dtype=float) for k, v in pos["ch_pos"].items()},
            {k: np.asarray(v, dtype=float) for k, v in marks.items()})


def ten_twenty() -> dict:
    """Every 10-05 place on fsaverage's scalp (head frame, m), by lower-case
    name."""
    return {k.lower(): v for k, v in montage("standard_1005")[0].items()}


def fsaverage_marks() -> dict:
    """fsaverage's fiducials in its head frame (``standard_1005``'s)."""
    return montage("standard_1005")[1]


@lru_cache(maxsize=1)
def sphere_warp():
    """MNE's spherical caps (BioSemi's, Easycap's frame) carried onto
    fsaverage: a thin-plate warp of BioSemi 64's 10-20 electrodes onto their
    ``standard_1005`` places."""
    from scipy.interpolate import RBFInterpolator

    cap, places = montage("biosemi64")[0], ten_twenty()
    names = [n for n in cap if n.lower() in places]
    return RBFInterpolator(np.asarray([cap[n] for n in names]),
                           np.asarray([places[n.lower()] for n in names]),
                           kernel="thin_plate_spline")


def axis_scales(src: dict, dst: dict) -> np.ndarray:
    """The scales along x, y and z taking fiducials ``src`` to ``dst``:
    between the ears, from their middle to the nasion, and up their mean."""
    def ears(m):
        return float(np.linalg.norm(m["RPA"] - m["LPA"]))

    def nose(m):
        return float(np.linalg.norm(m["NAS"] - (m["RPA"] + m["LPA"]) / 2))

    sx, sy = ears(dst) / ears(src), nose(dst) / nose(src)
    return np.asarray([sx, sy, (sx + sy) / 2])


_BANK_NAME = re.compile(r"^([A-Za-z]{1,2})(\d+)$")


def bank_named(names: Sequence[str]) -> bool:
    """True when most of ``names`` number a cap by banks (A1..D32, E1..E129)
    rather than name 10-20 places: letters and a number, some number above
    10 (no 10-20, 10-10 or 10-05 name has one). Such a cap shares a few names
    with the 10-20 system by accident (C3, A1) and is never placed by them."""
    found = [m for m in (_BANK_NAME.match(str(n).strip()) for n in names) if m]
    if not names or len(found) < len(names) / 2:
        return False
    return any(int(m.group(2)) > 10 for m in found)


def _caps_of(names: Sequence[str]) -> list[str]:
    """The caps MNE ships that name most of ``names`` (ties all kept); none
    when none names half."""
    hits = {cap: sum(n in montage(cap)[0] for n in names) for cap in caps()}
    best = max(hits.values(), default=0)
    if not best or best < len(names) / 2:
        return []
    return [cap for cap, got in hits.items() if got == best]


def places_of(names: Sequence[str], cap: Optional[str] = None) -> tuple[dict, str]:
    """Each electrode's place on fsaverage its name gives, and how: a 10-05
    name's place; else (a cap numbered by banks, or named by its maker) its
    cap's place. ({}, "") when no name gives one."""
    if not bank_named(names):
        places = ten_twenty()
        named = {}
        for n in names:
            key = _ten_twenty_key(n, places)
            if key is not None:
                named[n] = places[key]
        if len(named) >= MIN_ANCHORS:
            return named, "10-20 names"
    cap = cap or next(iter(_caps_of(names)), None)
    return (_cap_places(names, cap), f"the {cap} cap's layout") if cap else ({}, "")


_WORDS = re.compile(r"[\s\-:/]+")


def _ten_twenty_key(name: str, places: dict) -> Optional[str]:
    """The 10-05 name a channel stands for: its own, or the electrode of a
    referenced name (``Fp1-M2``, ``EEG C3:A2``), as the 2-D map reads it."""
    key = str(name).strip().lower()
    if key in places:
        return key
    for word in _WORDS.split(key):
        if word in places:
            return word
    return None


def _cap_places(names: Sequence[str], cap: str) -> dict:
    """A cap template's places on fsaverage: a spherical cap (BioSemi's,
    Easycap's frame) by :func:`sphere_warp`, one drawn on a head by its
    fiducials."""
    pos, marks = montage(cap)
    named = [n for n in names if n in pos]
    p = np.asarray([pos[n] for n in named])
    if all(np.allclose(marks[k], montage("biosemi64")[1][k], atol=1e-3) for k in marks):
        return dict(zip(named, sphere_warp()(p)))
    return dict(zip(named, p * axis_scales(marks, fsaverage_marks())))


def sphere_fiducials(marks: dict) -> bool:
    """Fiducials drawn on a sphere with its electrodes, not a head's."""
    ears = float(np.linalg.norm(marks["RPA"] - marks["LPA"]))
    nose = float(np.linalg.norm(marks["NAS"] - (marks["RPA"] + marks["LPA"]) / 2))
    return ears > 0 and nose / ears < SPHERE_FIDUCIALS


def on_a_sphere(e: np.ndarray) -> bool:
    """Electrodes on a sphere (:data:`ON_A_SPHERE`): a template's cap."""
    from .data.sensors import _sphere_centre

    if len(e) < 4:
        return False
    r = np.linalg.norm(e - _sphere_centre(e), axis=1)
    return float(np.std(r)) < ON_A_SPHERE * float(np.mean(r))


# -- placing the head --------------------------------------------------------------


@dataclass
class HeadPlacement:
    """fsaverage's head placed under a recording's sensors: its vertices and
    triangles in the recording's head frame (m), the transform (``matrix``
    times a point, plus ``shift``), how (``how``: "fiducials", "10-20 names",
    a cap's layout, or "head shape" for MEG), and for EEG each electrode
    where it is drawn on the scalp (``drawn``), its distance to the scalp
    before (``distances``, m) and those left off the head (``off_scalp``)."""

    vertices: np.ndarray
    triangles: np.ndarray
    matrix: np.ndarray
    shift: np.ndarray
    how: str
    names: list = field(default_factory=list)
    drawn: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    distances: np.ndarray = field(default_factory=lambda: np.zeros(0))
    note: str = ""
    places: dict = field(default_factory=dict)
    on_sphere: bool = False
    off_scalp: list = field(default_factory=list)

    def apply(self, points) -> np.ndarray:
        """Points of fsaverage's frame in the recording's."""
        return np.asarray(points, dtype=float).reshape(-1, 3) @ self.matrix.T + self.shift

    def mesh(self, fine: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """The placed head, finer for a field painted on it."""
        if not fine:
            return self.vertices, self.triangles
        rr, tris = average_head(True)
        return self.apply(rr), tris


_PLACED: dict = {}


def place_eeg(names: Sequence[str], electrodes, marks: dict
              ) -> tuple[Optional[HeadPlacement], str]:
    """fsaverage's head under EEG electrodes (the module's text): (the
    placement, "") or (None, a key of :data:`WHY_ALONE`). Cached: a
    recording's cap is placed once."""
    e = np.asarray(electrodes, dtype=float).reshape(-1, 3)
    marks = {k: np.asarray(v, dtype=float) for k, v in (marks or {}).items()
             if k in ("NAS", "LPA", "RPA")}
    key = ("eeg", tuple(names), np.round(e, 5).tobytes(),
           tuple(sorted((k, np.round(v, 5).tobytes()) for k, v in marks.items())))
    if key not in _PLACED:
        if len(_PLACED) > 32:
            _PLACED.clear()
        _PLACED[key] = _place(list(names), e, marks)
    return _PLACED[key]


def _place(names: list, e: np.ndarray, marks: dict):
    if len(e) < MIN_ELECTRODES:
        return None, "few"
    places, how = _best_places(names, e)
    anchors = [k for k, n in enumerate(names) if n in places]
    placed, note = _by_fiducials(names, e, marks, places, how, anchors)
    if placed is not None:
        return placed, ""
    if len(anchors) < MIN_ANCHORS:
        return None, "unknown"
    matrix, shift = place_by_names(np.asarray([places[names[k]] for k in anchors]), e[anchors])
    if _misfit(matrix, shift, names, e, places, anchors) > NAMES_LIMIT:
        return None, "custom" if how.startswith("the ") else "misfit"
    out = _placed(names, e, matrix, shift, how, places, anchors if on_a_sphere(e) else None)
    out.note = note
    return out, ""


def _by_fiducials(names, e, marks, places, how, anchors):
    """The placement by the recording's fiducials, or None and why not ("" with
    none). Only 10-20 names can say the fiducials are not the head's."""
    if not {"NAS", "LPA", "RPA"} <= set(marks):
        return None, ""
    if sphere_fiducials(marks):
        return None, ("The recording's fiducials are not used: they lie on one circle with "
                      "its electrodes (a spherical template's landmarks), not on a head.")
    matrix, shift = place_by_fiducials(e, marks)
    named = anchors if how == "10-20 names" else []
    miss = _misfit(matrix, shift, names, e, places, named)
    if len(named) < MIN_ANCHORS or miss <= FIDUCIALS_LIMIT:
        return _placed(names, e, matrix, shift, "fiducials", places), ""
    return None, (f"The recording's fiducials are not used: its electrodes' names place it "
                  f"{miss * 1000:.0f} mm away from them (a template's landmarks, not the "
                  "head's).")


def _best_places(names: list, e: np.ndarray):
    """:func:`places_of`; when several of MNE's caps name the electrodes alike,
    the one their positions fit best."""
    places, how = places_of(names)
    tied = _caps_of(names) if how.startswith("the ") else []
    if len(tied) < 2:
        return places, how
    fits = []
    for cap in tied:
        p, h = places_of(names, cap)
        k = [i for i, n in enumerate(names) if n in p]
        if len(k) >= MIN_ANCHORS:
            m, t = place_by_names(np.asarray([p[names[i]] for i in k]), e[k])
            fits.append((_misfit(m, t, names, e, p, k), p, h))
    return min(fits, key=lambda f: f[0])[1:] if fits else (places, how)


def _misfit(matrix, shift, names, e, places, anchors) -> float:
    if not anchors:
        return 0.0
    p = np.asarray([places[names[k]] for k in anchors]) @ matrix.T + shift
    return float(np.median(np.linalg.norm(p - e[anchors], axis=1)))


def place_by_fiducials(e: np.ndarray, marks: dict, above: float = ABOVE_SCALP
                       ) -> tuple[np.ndarray, np.ndarray]:
    """fsaverage's fiducials onto ``marks`` exactly across and front to back;
    up the mean of the two scales, adjusted within :data:`FIDUCIAL_RESIDUAL`
    so the points ``e`` lie ``above`` the scalp (least squares, robust):
    (matrix, shift)."""
    from scipy.optimize import least_squares

    src, dst = fsaverage_marks(), marks
    keys = ("NAS", "LPA", "RPA")
    a = np.asarray([[src[k][0], src[k][1], 1.0] for k in keys])
    plane = np.linalg.solve(a, np.asarray([[dst[k][0], dst[k][1]] for k in keys]))
    start = axis_scales(src, dst)[2]
    matrix = np.eye(3)
    matrix[:2, :2] = plane[:2].T
    shift = np.r_[plane[2], 0.0]
    if len(e):
        rr, tris = average_head()
        r = np.linalg.norm(e - shift, axis=1)
        dirs = (e - shift) / np.where(r > 0, r, 1.0)[:, None]

        def residuals(z):
            m = matrix.copy()
            m[2, 2] = z[0]
            return r - crossing(shift, dirs, rr @ m.T + shift, tris) - above

        lo, hi = start * (1 - FIDUCIAL_RESIDUAL), start * (1 + FIDUCIAL_RESIDUAL)
        start = least_squares(residuals, [start], bounds=([lo], [hi]), loss="soft_l1",
                              f_scale=0.005).x[0]
    matrix[2, 2] = start
    return matrix, shift


def place_by_names(places: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turn, the scales along fsaverage's axes (:data:`SCALE_BOUNDS`) and
    the shift carrying ``places`` onto ``at`` (least squares, robust: a
    mislabelled electrode pulls little): (matrix, shift)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def residuals(x):
        return (Rotation.from_rotvec(x[:3]).apply(places * x[3:6]) + x[6:] - at).ravel()

    lo = np.r_[[-np.pi] * 3, [SCALE_BOUNDS[0]] * 3, [-0.3] * 3]
    hi = np.r_[[np.pi] * 3, [SCALE_BOUNDS[1]] * 3, [0.3] * 3]
    x0 = np.r_[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, at.mean(axis=0) - places.mean(axis=0)]
    x = least_squares(residuals, np.clip(x0, lo, hi), bounds=(lo, hi), loss="soft_l1",
                      f_scale=0.01).x
    return Rotation.from_rotvec(x[:3]).as_matrix() @ np.diag(x[3:6]), x[6:]


def _placed(names, e, matrix, shift, how, places, sphere_anchors=None) -> HeadPlacement:
    """The placement: the head's vertices, each electrode on the scalp, its
    distance before. A cap on a sphere (a template's) is drawn at its places:
    a thin-plate warp of the sphere onto them, on the placed head."""
    from scipy.interpolate import RBFInterpolator

    rr, tris = average_head()
    vertices = rr @ matrix.T + shift
    at = e
    if sphere_anchors is not None:
        warp = RBFInterpolator(e[sphere_anchors],
                               np.asarray([places[names[k]] for k in sphere_anchors]),
                               kernel="thin_plate_spline")
        at = warp(e) @ matrix.T + shift
    drawn = on_scalp(at, shift, vertices, tris)
    distances = surface_distances(e, vertices, tris)
    off = (distances > OFF_SCALP) & (sphere_anchors is None)
    drawn[off] = e[off]
    return HeadPlacement(vertices, tris, matrix, shift, how, list(names), drawn, distances,
                         places=places, on_sphere=sphere_anchors is not None,
                         off_scalp=[n for n, o in zip(names, off) if o])


def place_meg(marks: dict, head_points=None, electrodes=None) -> HeadPlacement:
    """The average head inside a MEG helmet: by the recording's fiducials, its
    height fitted to the digitised head points (or, with fewer than ten, the
    EEG electrodes); without fiducials, scaled as a whole by the head shape's
    size (:func:`head_scale`). Cached."""
    marks = {k: np.asarray(v, dtype=float) for k, v in (marks or {}).items()
             if k in ("NAS", "LPA", "RPA")}
    points = np.asarray(head_points if head_points is not None else np.zeros((0, 3)),
                        dtype=float).reshape(-1, 3)
    elec = np.asarray(electrodes if electrodes is not None else np.zeros((0, 3)),
                      dtype=float).reshape(-1, 3)
    key = ("meg", np.round(points, 5).tobytes(), np.round(elec, 5).tobytes(),
           tuple(sorted((k, np.round(v, 5).tobytes()) for k, v in marks.items())))
    if key in _PLACED:
        return _PLACED[key]
    rr, tris = average_head()
    if {"NAS", "LPA", "RPA"} <= set(marks):
        if len(points) >= 10:
            matrix, shift = place_by_fiducials(points, marks, 0.0)
        elif len(elec) >= 10:
            matrix, shift = place_by_fiducials(elec, marks, ABOVE_SCALP)
        else:
            matrix, shift = place_by_fiducials(np.zeros((0, 3)), marks)
        how = "fiducials"
    else:
        matrix, shift = np.eye(3) * head_scale(marks, points), np.zeros(3)
        how = "head shape" if len(points) >= 30 else "average size"
    out = HeadPlacement(rr @ matrix.T + shift, tris, matrix, shift, how)
    if len(_PLACED) > 32:
        _PLACED.clear()
    _PLACED[key] = out
    return out


def head_scale(marks: dict, head_points) -> float:
    """How much to scale fsaverage's head to the recording's: by its ears and
    nasion, else by the sphere through its head points; 0.92 (an adult head)
    without either; :data:`HEAD_MARGIN` smaller."""
    from .data.sensors import _sphere_centre

    scale = 0.92
    if {"NAS", "LPA", "RPA"} <= set(marks):
        ears = float(np.linalg.norm(marks["RPA"] - marks["LPA"]))
        nose = float(np.linalg.norm(marks["NAS"] - (marks["RPA"] + marks["LPA"]) / 2))
        if ears > 0.05 and nose > 0.05:
            scale = (ears / FSAVERAGE_EARS + nose / FSAVERAGE_NOSE) / 2
    else:
        pts = np.asarray(head_points, dtype=float).reshape(-1, 3)
        if len(pts) >= 30:
            centre = _sphere_centre(pts)
            scale = float(np.median(np.linalg.norm(pts - centre, axis=1))) / 0.095
    return float(np.clip(scale, 0.7, 1.2)) * HEAD_MARGIN


def on_scalp(points, centre, vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Each point moved along the line from ``centre`` to :data:`ABOVE_SCALP`
    above the scalp (the line's farthest crossing of it)."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    d = p - centre
    r = np.linalg.norm(d, axis=1)
    dirs = d / np.where(r > 0, r, 1.0)[:, None]
    return centre + dirs * (crossing(centre, dirs, vertices, tris) + ABOVE_SCALP)[:, None]


def crossing(origin, dirs: np.ndarray, vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Along each unit direction from ``origin``, the distance to the mesh's
    farthest crossing (Moller-Trumbore); 0 where a line crosses nothing."""
    origin = np.asarray(origin, dtype=float)
    v0 = vertices[tris[:, 0]] - origin
    e1 = vertices[tris[:, 1]] - vertices[tris[:, 0]]
    e2 = vertices[tris[:, 2]] - vertices[tris[:, 0]]
    p = np.cross(dirs[:, None, :], e2[None, :, :])
    det = np.einsum("mk,nmk->nm", e1, p)
    ok = np.abs(det) > 1e-15
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = -v0
    u = np.einsum("mk,nmk->nm", s, p) * inv
    q = np.cross(s, e1)
    w = (dirs @ q.T) * inv
    t = np.einsum("mk,mk->m", e2, q)[None, :] * inv
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0)
    return np.where(hit, t, 0.0).max(axis=1)


def surface_distances(points, vertices: np.ndarray, tris: np.ndarray, near: int = 24
                      ) -> np.ndarray:
    """Each point's distance to the mesh (the nearest point of the ``near``
    triangles whose centres are nearest)."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if not len(pts):
        return np.zeros(0)
    corners = vertices[tris]
    _d, idx = cKDTree(corners.mean(axis=1)).query(pts, k=min(near, len(tris)))
    idx = np.asarray(idx).reshape(len(pts), -1)
    best = np.full(len(pts), np.inf)
    for col in idx.T:
        a, b, c = corners[col, 0], corners[col, 1], corners[col, 2]
        best = np.minimum(best, np.linalg.norm(pts - _closest_on_triangle(pts, a, b, c), axis=1))
    return best


def _closest_on_triangle(p, a, b, c) -> np.ndarray:
    """The point of each triangle (a, b, c) nearest each point p (Ericson's
    regions), row by row."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp, cp = p - b, p - c
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) > 1e-18, denom, 1e-18)
    v, w = vb / denom, vc / denom
    out = a + ab * v[:, None] + ac * w[:, None]
    regions = [
        (d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
        (d6 >= 0) & (d5 <= d6), (vb <= 0) & (d2 >= 0) & (d6 <= 0),
        (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)]

    def ratio(num, den):
        return np.where(den != 0, num / np.where(den != 0, den, 1), 0)

    picks = [a, b, a + ab * ratio(d1, d1 - d3)[:, None], c, a + ac * ratio(d2, d2 - d6)[:, None],
             b + (c - b) * ratio(d4 - d3, (d4 - d3) + (d5 - d6))[:, None]]
    done = np.zeros(len(p), dtype=bool)
    for mask, point in zip(regions, picks):
        use = mask & ~done
        out[use] = point[use]
        done |= use
    return out


# -- words -------------------------------------------------------------------------


def placed_words(p: Optional[HeadPlacement], *, on_scalp_drawn: bool = True) -> str:
    """How the average head was placed, in a sentence (and why the
    recording's fiducials were not used; electrodes left off the head)."""
    if p is None:
        return ""
    how = {"fiducials": "by the recording's fiducials (the nasion and the ears)",
           "10-20 names": "by its electrodes' 10-20 names",
           "head shape": "by the size of the digitised head shape",
           "average size": "at an adult's size (the recording gives no fiducials or head "
                           "shape)"}.get(p.how, f"by {p.how}, matched by its electrodes' names")
    parts = [f"The average head (fsaverage, MNE's) is placed {how}."]
    if p.names:
        if not on_scalp_drawn:
            parts.append("Each electrode is drawn where it was recorded.")
        elif p.on_sphere:
            parts.append("The electrodes lie on a sphere (a template's cap, not measured on a "
                         "head), so each is drawn at its place on the scalp.")
        elif len(p.off_scalp) < len(p.names):
            parts.append("Each electrode is drawn on its scalp.")
        mm = sorted(round(float(d) * 1000) for n, d in zip(p.names, p.distances)
                    if n in p.off_scalp)
        if len(mm) == 1:
            parts.append(f"{p.off_scalp[0]} lies {mm[0]} mm from the scalp, not on the head: "
                         "it is drawn where it was recorded.")
        elif mm:
            span = f"{mm[0]} mm" if mm[0] == mm[-1] else f"{mm[0]} to {mm[-1]} mm"
            parts.append(f"{len(mm)} electrodes lie {span} from the scalp, not on the head: they "
                         "are drawn where they were recorded.")
    if p.note:
        parts.append(p.note)
    return " ".join(parts)


def alone_words(reason: str, n: int) -> str:
    """Why the electrodes are drawn without a head."""
    return WHY_ALONE.get(reason, "").format(n=n)


__all__ = ["ABOVE_SCALP", "FIDUCIALS_LIMIT", "FIDUCIAL_RESIDUAL", "HEAD_MARGIN",
           "MIN_ANCHORS", "MIN_ELECTRODES", "NAMES_LIMIT", "NECK_CUT", "OFF_SCALP",
           "ON_A_SPHERE", "SCALE_BOUNDS", "SPHERE_FIDUCIALS", "WHY_ALONE", "HeadPlacement",
           "alone_words", "average_head", "axis_scales", "bank_named", "caps", "crossing",
           "cut_surface", "fsaverage_marks", "head_scale", "montage", "on_a_sphere",
           "on_scalp", "place_by_fiducials", "place_by_names", "place_eeg", "place_meg",
           "placed_words", "places_of", "sphere_fiducials", "sphere_warp", "subdivided",
           "surface_distances", "ten_twenty"]
