"""Unit test untuk perhitungan titik tengah pasangan waypoint gate."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boat_controller import BoatError  # noqa: E402
from waypoint_midpoint import Waypoint, compute_gate_midpoints, haversine_m  # noqa: E402


def test_compute_gate_midpoints_three_pairs():
    waypoints = [
        Waypoint(1, -7.5600, 110.8502),
        Waypoint(2, -7.5600, 110.8500),
        Waypoint(3, -7.5598, 110.8500),
        Waypoint(4, -7.5598, 110.8502),
        Waypoint(5, -7.5596, 110.8502),
        Waypoint(6, -7.5596, 110.8500),
    ]
    mids = compute_gate_midpoints(waypoints)

    assert len(mids) == 3
    assert mids[0].lat == pytest.approx(-7.5600)
    assert mids[0].lon == pytest.approx(110.8501)
    assert mids[1].lat == pytest.approx(-7.5598)
    assert mids[1].lon == pytest.approx(110.8501)
    assert mids[2].lat == pytest.approx(-7.5596)
    assert mids[2].lon == pytest.approx(110.8501)


def test_compute_gate_midpoints_rejects_empty_or_odd():
    with pytest.raises(BoatError):
        compute_gate_midpoints([])

    with pytest.raises(BoatError, match="ganjil"):
        compute_gate_midpoints([Waypoint(1, 0.0, 0.0), Waypoint(2, 0.0, 1.0), Waypoint(3, 1.0, 1.0)])


def test_haversine_distance_sanity():
    assert haversine_m(-7.56, 110.85, -7.56, 110.85) == pytest.approx(0.0)
    # 0.0001 derajat lintang ~ 11.1 meter
    dist = haversine_m(-7.5600, 110.8500, -7.5599, 110.8500)
    assert 10.5 < dist < 11.8
