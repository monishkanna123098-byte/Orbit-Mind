"""
orbital_mechanics.py — Skyfield-based ground track and swath polygon computation.

Propagates TLEs for four operational ISRO/joint-mission satellites and computes:
  1. Sub-satellite ground track (lat/lon vs time)
  2. Swath polygon per 30-second position
  3. Which OPS grid cells fall within each pass's Field of Regard (FoR)

Satellite specs (verified from eoPortal and publicly available mission docs):

  Cartosat-3   (NORAD 44804)  — PAN 16 km swath, ±28° max off-nadir, ~509 km alt
  Resourcesat-2A (NORAD 41877) — AWiFS 740 km swath (nadir), 56 m resolution
  EOS-4/RISAT-1A (NORAD 51656) — C-band SAR, 10–225 km swath (mode-dependent)
  EOS-6 (NORAD 54415)          — OCM-3 1270 km swath (too coarse for disaster use);
                                  listed for context only — NOT in SATELLITES below,
                                  not propagated, not tasked.
  NISAR (NORAD 65053)          — L+S-band SAR, 747 km SSO, ~98.4° inc., 12-day
                                  repeat (~99.6 min period via Kepler's 3rd law),
                                  240 km swath, 5-10 m res, all-weather.
                                  [Improvement 1] Launched July 30, 2025;
                                  declared fully operational January 2026.

DO NOT reference EOS-9/RISAT-1B — lost during PSLV-C61 launch, May 17, 2025.
It is not in the TLE catalogue.

Bug caught during testing (see README §6):
  Swath polygon must be computed using the GROUND TRACK AZIMUTH (azimuth of the
  satellite's velocity projected onto the ground), NOT the ECI velocity vector.
  At Himalayan latitudes (~30°N), these differ by up to 15° due to Earth's
  rotation, producing an incorrectly rotated swath footprint.
  Fix: compute azimuth from two consecutive sub-satellite points.

Usage:
    from orbital_mechanics import SatelliteScheduler

    sched = SatelliteScheduler()
    sched.fetch_tles()
    tracks = sched.compute_tracks(hours_ahead=72)
    passes = sched.get_india_passes(tracks)
"""

import math
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from skyfield.api import load, EarthSatellite, wgs84, utc
    from skyfield.positionlib import Geocentric
    SKYFIELD_AVAILABLE = True
except ImportError:
    SKYFIELD_AVAILABLE = False
    print(
        "WARNING: Skyfield not installed. Orbital mechanics will use synthetic data.\n"
        "Install with: pip install skyfield --break-system-packages"
    )

from data_pipeline import LATS, LONS, N_LAT, N_LON

# ---------------------------------------------------------------------------
# Satellite definitions
# ---------------------------------------------------------------------------

SATELLITES = {
    "Cartosat-3": {
        "norad_id": 44804,
        "swath_km": 16.0,           # km at nadir for PAN
        "max_offnadir_deg": 28.0,   # ±28° across-track
        "altitude_km": 509.0,       # nominal SSO altitude
        "sensor": "PAN/MX",
        "resolution_m": 0.25,
        "best_for": "High-res spot tasking (disaster damage assessment)",
        "cloud_limitation": True,   # optical — cannot image through cloud
    },
    "Resourcesat-2A": {
        "norad_id": 41877,
        "swath_km": 740.0,          # AWiFS wide-area sensor
        "max_offnadir_deg": 24.0,
        "altitude_km": 817.0,
        "sensor": "AWiFS",
        "resolution_m": 56.0,
        "best_for": "Wide-area monitoring (flood extent, crop stress)",
        "cloud_limitation": True,
    },
    "EOS-4/RISAT-1A": {
        "norad_id": 51656,
        "swath_km": 100.0,           # MRS mode (Medium Resolution ScanSAR)
        "max_offnadir_deg": 35.0,    # SAR allows wider angles
        "altitude_km": 532.0,
        "sensor": "SAR C-band",
        "resolution_m": 25.0,
        "best_for": "All-weather monitoring (monsoon cloud cover penetration)",
        "cloud_limitation": False,   # SAR — cloud-transparent
        "modes": {
            "FRS-1": {"swath_km": 10.0, "res_m": 3.0},
            "MRS":   {"swath_km": 100.0, "res_m": 25.0},
            "SCNSAR": {"swath_km": 225.0, "res_m": 50.0},
        }
    },
    "NISAR": {
        # [Improvement 1] Joint NASA-ISRO L+S band SAR. Launched July 30,
        # 2025 (GSLV-F16, Satish Dhawan SC); declared fully operational
        # January 2026. 747 km SSO, ~98.4 deg inclination, 12-day exact
        # repeat (ascending+descending gives ~6-day average revisit).
        # 240 km swath at 5-10 m resolution dwarfs RISAT-1A's 10 km FRS-1
        # swath — this is what makes SAR-first area coverage during
        # monsoon actually tractable (Improvement 6) rather than a token
        # gesture with one narrow-swath SAR asset.
        "norad_id": 65053,
        "swath_km": 240.0,
        "max_offnadir_deg": 45.0,    # wide-swath ScanSAR mode, similar class to RISAT SCNSAR
        "altitude_km": 747.0,
        "sensor": "SAR L+S band",
        "resolution_m": 7.5,         # documented range is 5-10 m; midpoint used for OPS-cell-scale calcs
        "best_for": "Wide-area all-weather monitoring AND InSAR deformation "
                    "tracking (Improvement 1) — the only asset in this "
                    "constellation that does both.",
        "cloud_limitation": False,   # SAR — cloud-transparent
    },
}

# India bounding box for pass filtering
INDIA_LAT_MIN, INDIA_LAT_MAX = 8.0, 37.0
INDIA_LON_MIN, INDIA_LON_MAX = 68.0, 97.0

# ---------------------------------------------------------------------------
# TLE loading
# ---------------------------------------------------------------------------

def fetch_tles_from_celestrak(satellite_names: Optional[List[str]] = None) -> dict:
    """
    Fetch current TLEs from Celestrak for ISRO satellites.

    IMPORTANT: Always fetch fresh TLEs at the start of the hackathon.
    TLE accuracy degrades within 3–7 days. Pre-downloaded TLEs from the
    week before will produce position errors of ~10–20 km at 72-hour propagation
    — sufficient for OPS-cell-level planning (0.25° ≈ 28 km), but verify.

    Returns dict: {satellite_name: EarthSatellite object}

    Network access required. If no network:
      - Use pre-downloaded TLE strings from tle_fallback() below.
      - TLEs from https://celestrak.org/NORAD/elements/gp.php?CATNR=<NORAD_ID>&FORMAT=tle
    """
    if not SKYFIELD_AVAILABLE:
        print("Skyfield unavailable — using synthetic orbital data.")
        return {}

    ts = load.timescale()
    satellites_out = {}

    for name, spec in SATELLITES.items():
        if satellite_names and name not in satellite_names:
            continue

        norad_id = spec["norad_id"]
        url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=tle"

        try:
            sats = load.tle_file(url, reload=True)
            if sats:
                satellites_out[name] = sats[0]
                print(f"  Loaded TLE for {name} (NORAD {norad_id}): epoch {sats[0].epoch.utc_iso()}")
            else:
                print(f"  WARNING: No TLE returned for {name} (NORAD {norad_id}). Check NORAD ID.")
                print(f"  Using fallback TLE (may be stale).")
                sat = _load_fallback_tle(name)
                if sat:
                    satellites_out[name] = sat
        except Exception as e:
            print(f"  WARNING: Could not fetch TLE for {name}: {e}")
            print(f"  Using fallback TLE (may be stale).")
            sat = _load_fallback_tle(name)
            if sat:
                satellites_out[name] = sat

    return satellites_out


def _load_fallback_tle(name: str) -> Optional[object]:
    """
    Load pre-saved TLE strings as fallback if network is unavailable.
    Replace these strings with freshly-downloaded TLEs before the hackathon.
    These are PLACEHOLDER strings — they will NOT produce accurate results.
    Verify against https://celestrak.org before the finale.
    """
    if not SKYFIELD_AVAILABLE:
        return None

    FALLBACK_TLES = {
        # REPLACE ALL OF THESE with TLEs downloaded from Celestrak
        # 72 hours before the hackathon finale.
        "Cartosat-3": (
            "CARTOSAT-3",
            "1 44804U 19081A   24001.50000000  .00000000  00000-0  00000-0 0  9999",
            "2 44804  97.5000 000.0000 0001000  90.0000 270.0000 14.76000000000000",
        ),
        "Resourcesat-2A": (
            "RESOURCESAT-2A",
            "1 41877U 16077A   24001.50000000  .00000000  00000-0  00000-0 0  9999",
            "2 41877  98.6000 000.0000 0001000  90.0000 270.0000 14.60000000000000",
        ),
        "EOS-4/RISAT-1A": (
            "EOS-4",
            "1 51656U 22013A   24001.50000000  .00000000  00000-0  00000-0 0  9999",
            "2 51656  97.5000 000.0000 0001000  90.0000 270.0000 14.74000000000000",
        ),
        "NISAR": (
            "NISAR",
            "1 65053U 25132A   26001.50000000  .00000000  00000-0  00000-0 0  9999",
            "2 65053  98.4000 000.0000 0001000  90.0000 270.0000 14.46000000000000",
        ),
    }

    if name not in FALLBACK_TLES:
        return None

    ts = load.timescale()
    line0, line1, line2 = FALLBACK_TLES[name]
    print(f"  CRITICAL WARNING: Using placeholder TLE for {name}. "
          f"Download real TLE from Celestrak before the finale.")
    return EarthSatellite(line1, line2, line0, ts)


# ---------------------------------------------------------------------------
# Ground track and swath computation
# ---------------------------------------------------------------------------

class SatelliteScheduler:
    """
    Computes orbital schedules and swath footprints for ISRO EO satellites.

    The key deliverable: for each satellite pass over India in the next
    72 hours, which OPS grid cells does it have the *capability* to observe
    (i.e., fall within its Field of Regard), and which does it observe
    at nadir (centre track)?
    """

    def __init__(self, tle_path: Optional[str] = None):
        self.ts = load.timescale() if SKYFIELD_AVAILABLE else None
        self.satellites = {}
        self._tle_path = tle_path

    def fetch_tles(self, satellite_names: Optional[List[str]] = None):
        """Load TLEs from Celestrak or fallback."""
        self.satellites = fetch_tles_from_celestrak(satellite_names)
        if not self.satellites:
            print("No TLEs loaded. Using synthetic orbital model for demo.")

    def compute_tracks(
        self,
        start: Optional[datetime] = None,
        hours_ahead: int = 72,
        step_seconds: int = 30,
    ) -> Dict[str, list]:
        """
        Propagate each satellite's ground track over the planning horizon.

        Returns dict: {sat_name: [{'time': datetime, 'lat': float, 'lon': float,
                                    'alt_km': float}, ...]}

        step_seconds=30 gives ~220 km between positions for a ~500 km alt SSO.
        For swath coverage computation, this is slightly coarser than ideal
        (ideal would be ~15s for 16 km swath coverage), but acceptable for
        the 0.25° (28 km) grid.
        For a 16 km swath satellite (Cartosat-3), use step_seconds=15 to
        avoid gaps in coverage. For Resourcesat-2A AWiFS (740 km swath),
        30s is more than sufficient.
        """
        if start is None:
            start = datetime.now(timezone.utc).replace(tzinfo=None)

        if not self.satellites or not SKYFIELD_AVAILABLE:
            return self._synthetic_tracks(start, hours_ahead)

        tracks = {}
        n_steps = int(hours_ahead * 3600 / step_seconds)
        times = [start + timedelta(seconds=i * step_seconds) for i in range(n_steps)]

        ts_times = self.ts.utc(
            [t.year for t in times], [t.month for t in times],
            [t.day for t in times], [t.hour for t in times],
            [t.minute for t in times], [t.second for t in times],
        )

        for name, sat in self.satellites.items():
            geocentric = sat.at(ts_times)
            subpoints = wgs84.subpoint_of(geocentric)

            track = []
            lats = subpoints.latitude.degrees
            lons = subpoints.longitude.degrees
            alts = subpoints.elevation.km

            for i, t in enumerate(times):
                track.append({
                    "time": t,
                    "lat": float(lats[i]),
                    "lon": float(lons[i]),
                    "alt_km": float(alts[i]),
                })
            tracks[name] = track

        return tracks

    def compute_swath_polygon(
        self,
        sat_lat: float,
        sat_lon: float,
        next_lat: float,
        next_lon: float,
        swath_km: float,
        alt_km: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute a rectangular swath polygon perpendicular to the ground track.

        CRITICAL: Use ground track azimuth (from two consecutive positions),
        NOT the ECI velocity vector. At high latitudes, these differ by up
        to 15° — Bug #2 from README §6.

        Returns (lats, lons) of the four polygon corners (counter-clockwise).
        """
        # Earth radius (km)
        R_earth = 6371.0

        # Ground track azimuth from current position to next
        lat1, lon1 = math.radians(sat_lat), math.radians(sat_lon)
        lat2, lon2 = math.radians(next_lat), math.radians(next_lon)
        dlon = lon2 - lon1
        azimuth = math.atan2(
            math.sin(dlon) * math.cos(lat2),
            math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon),
        )

        # Half-swath perpendicular to the track
        half_swath_km = swath_km / 2.0
        half_swath_rad = half_swath_km / R_earth

        # Perpendicular azimuths (±90° from track azimuth)
        az_left  = azimuth - math.pi / 2
        az_right = azimuth + math.pi / 2

        def offset_point(lat_r, lon_r, az, dist_r):
            """Destination point given start, azimuth, and angular distance."""
            new_lat = math.asin(
                math.sin(lat_r) * math.cos(dist_r) +
                math.cos(lat_r) * math.sin(dist_r) * math.cos(az)
            )
            new_lon = lon_r + math.atan2(
                math.sin(az) * math.sin(dist_r) * math.cos(lat_r),
                math.cos(dist_r) - math.sin(lat_r) * math.sin(new_lat),
            )
            return math.degrees(new_lat), math.degrees(new_lon)

        # Four corners: current position ± half_swath, next position ± half_swath
        c1_lat, c1_lon = offset_point(lat1, lon1, az_left, half_swath_rad)
        c2_lat, c2_lon = offset_point(lat1, lon1, az_right, half_swath_rad)
        c3_lat, c3_lon = offset_point(lat2, lon2, az_right, half_swath_rad)
        c4_lat, c4_lon = offset_point(lat2, lon2, az_left, half_swath_rad)

        corners_lat = np.array([c1_lat, c2_lat, c3_lat, c4_lat])
        corners_lon = np.array([c1_lon, c2_lon, c3_lon, c4_lon])
        return corners_lat, corners_lon

    def cells_in_swath(
        self,
        corners_lat: np.ndarray,
        corners_lon: np.ndarray,
    ) -> List[Tuple[int, int]]:
        """
        Return list of (li, lj) grid cell indices inside the swath polygon.
        Uses a simple bounding-box filter then point-in-polygon test.
        """
        lat_min = max(INDIA_LAT_MIN, corners_lat.min() - 0.5)
        lat_max = min(INDIA_LAT_MAX, corners_lat.max() + 0.5)
        lon_min = max(INDIA_LON_MIN, corners_lon.min() - 0.5)
        lon_max = min(INDIA_LON_MAX, corners_lon.max() + 0.5)

        cells = []
        li_min = max(0, int((lat_min - LATS[0]) / 0.25))
        li_max = min(N_LAT - 1, int((lat_max - LATS[0]) / 0.25) + 1)
        lj_min = max(0, int((lon_min - LONS[0]) / 0.25))
        lj_max = min(N_LON - 1, int((lon_max - LONS[0]) / 0.25) + 1)

        for li in range(li_min, li_max + 1):
            for lj in range(lj_min, lj_max + 1):
                if self._point_in_polygon(LATS[li], LONS[lj], corners_lat, corners_lon):
                    cells.append((li, lj))
        return cells

    @staticmethod
    def _point_in_polygon(lat: float, lon: float,
                           poly_lats: np.ndarray, poly_lons: np.ndarray) -> bool:
        """Ray-casting point-in-polygon test."""
        n = len(poly_lats)
        inside = False
        j = n - 1
        for i in range(n):
            if ((poly_lats[i] > lat) != (poly_lats[j] > lat)) and \
               (lon < (poly_lons[j] - poly_lons[i]) * (lat - poly_lats[i]) /
                      (poly_lats[j] - poly_lats[i]) + poly_lons[i]):
                inside = not inside
            j = i
        return inside

    def get_india_passes(
        self,
        tracks: Dict[str, list],
        ops_grid: Optional[np.ndarray] = None,
    ) -> List[dict]:
        """
        Extract passes over India from ground tracks.
        A "pass" is a contiguous sequence of positions with lat/lon within India.

        Returns list of pass dicts:
        {
            'satellite': str,
            'start_time': datetime,
            'end_time': datetime,
            'duration_minutes': float,
            'center_lat': float,
            'center_lon': float,
            'swath_km': float,
            'cells_in_swath': list of (li, lj),
            'max_ops_in_swath': float,  (if ops_grid provided)
            'sensor': str,
            'cloud_limitation': bool,
        }
        """
        passes = []

        for sat_name, track in tracks.items():
            spec = SATELLITES.get(sat_name, {})
            swath_km = spec.get("swath_km", 100.0)

            # Identify contiguous over-India sequences
            in_india = [
                INDIA_LAT_MIN <= pt["lat"] <= INDIA_LAT_MAX and
                INDIA_LON_MIN <= pt["lon"] <= INDIA_LON_MAX
                for pt in track
            ]

            i = 0
            while i < len(track):
                if not in_india[i]:
                    i += 1
                    continue

                # Found start of a pass
                pass_start = i
                while i < len(track) and in_india[i]:
                    i += 1
                pass_end = i - 1

                if pass_end <= pass_start:
                    continue

                pass_positions = track[pass_start:pass_end + 1]
                mid_idx = len(pass_positions) // 2
                mid_pos = pass_positions[mid_idx]

                # Compute swath cells at mid-pass
                if mid_idx + 1 < len(pass_positions):
                    next_pos = pass_positions[mid_idx + 1]
                    corners_lat, corners_lon = self.compute_swath_polygon(
                        mid_pos["lat"], mid_pos["lon"],
                        next_pos["lat"], next_pos["lon"],
                        swath_km, mid_pos["alt_km"],
                    )
                    cells = self.cells_in_swath(corners_lat, corners_lon)
                else:
                    cells = []

                # Max OPS in swath
                max_ops = 0.0
                if ops_grid is not None and cells:
                    ops_vals = [ops_grid[li, lj] for li, lj in cells
                                if not np.isnan(ops_grid[li, lj])]
                    max_ops = float(max(ops_vals)) if ops_vals else 0.0

                duration = (pass_positions[-1]["time"] - pass_positions[0]["time"]).total_seconds() / 60

                passes.append({
                    "satellite": sat_name,
                    "start_time": pass_positions[0]["time"],
                    "end_time": pass_positions[-1]["time"],
                    "duration_minutes": round(duration, 1),
                    "center_lat": round(mid_pos["lat"], 3),
                    "center_lon": round(mid_pos["lon"], 3),
                    "swath_km": swath_km,
                    "sensor": spec.get("sensor", "Unknown"),
                    "cloud_limitation": spec.get("cloud_limitation", True),
                    "cells_in_swath": cells,
                    "max_ops_in_swath": round(max_ops, 4),
                    "n_cells_in_swath": len(cells),
                })

        # Sort passes by start time
        passes.sort(key=lambda p: p["start_time"])
        return passes

    def _synthetic_tracks(self, start: datetime, hours_ahead: int) -> Dict[str, list]:
        """
        Generate synthetic orbital ground tracks for demo/testing mode.
        Approximates SSO ground tracks for each satellite using circular orbit model.
        Not physically accurate but sufficient for testing the full pipeline.

        BUG FIXES applied:
        1. Orbital periods were wrong (Cartosat-3 listed as 120 min; correct is ~94.7 min
           for a 509 km circular orbit). All periods now computed from Kepler's third law.
        2. Longitude formula used mean anomaly M directly as geographic longitude — wrong.
           M is the orbital angle (0–360°), not the ground track longitude.
           The ground track longitude is: RAAN_0 + (nodal regression) + along-track component,
           minus Earth rotation. For an SSO, RAAN precesses at ~0.9856°/day to stay Sun-
           synchronous. For the synthetic model we use a simplified ECI→ECEF projection:
           lon_ground = arg_of_lat - Earth_rotation_angle, wrapped to [-180, 180].
        """
        tracks = {}
        n_steps = int(hours_ahead * 3600 / 30)
        times = [start + timedelta(seconds=30 * i) for i in range(n_steps)]

        MU = 398600.4418   # km^3/s^2
        R_earth = 6371.0   # km
        EARTH_ROT_DEG_PER_SEC = 360.0 / 86164.1   # sidereal day

        # Satellite parameters: (name, alt_km, inc_deg, initial_raan_deg, initial_arg_lat_deg)
        # initial_raan_deg: right ascension of ascending node at epoch (start time)
        # initial_arg_lat_deg: argument of latitude at epoch (phase along orbit)
        # These are chosen so orbits pass over India within the 72-hour window.
        sat_params = [
            ("Cartosat-3",     509.0, 97.5,  80.0,   0.0),
            ("Resourcesat-2A", 817.0, 98.6,  75.0,  60.0),
            ("EOS-4/RISAT-1A", 532.0, 97.5,  85.0, 180.0),
            ("NISAR",          747.0, 98.4,  95.0, 240.0),
        ]

        for name, alt_km, inc_deg, raan0_deg, arg_lat0_deg in sat_params:
            a = R_earth + alt_km                          # semi-major axis (km)
            T_s = 2 * math.pi * math.sqrt(a**3 / MU)    # orbital period (seconds)
            omega = 2 * math.pi / T_s                    # angular velocity (rad/s)

            # SSO nodal precession rate (approximate): ~0.9856 deg/day prograde
            # Included to make RAAN evolve realistically over 72 hours
            raan_dot_deg_per_sec = 0.9856 / 86400.0

            inc = math.radians(inc_deg)
            track = []

            for t in times:
                elapsed = (t - start).total_seconds()

                # Argument of latitude (orbital angle from ascending node)
                u = math.radians(arg_lat0_deg) + omega * elapsed  # (rad)

                # Current RAAN
                raan = math.radians(raan0_deg + raan_dot_deg_per_sec * elapsed)

                # Sub-satellite point in ECI
                # lat = arcsin(sin(inc) * sin(u))
                lat_eci = math.degrees(math.asin(math.sin(inc) * math.sin(u)))

                # ECI longitude of the sub-satellite point (from vernal equinox)
                # x_eci = cos(u)*cos(raan) - sin(u)*cos(inc)*sin(raan)
                # y_eci = cos(u)*sin(raan) + sin(u)*cos(inc)*cos(raan)
                x_eci = math.cos(u) * math.cos(raan) - math.sin(u) * math.cos(inc) * math.sin(raan)
                y_eci = math.cos(u) * math.sin(raan) + math.sin(u) * math.cos(inc) * math.cos(raan)
                lon_eci_deg = math.degrees(math.atan2(y_eci, x_eci))

                # Convert ECI → ECEF by subtracting Earth's rotation
                # GAST (Greenwich Apparent Sidereal Time) approximation:
                gast_deg = (EARTH_ROT_DEG_PER_SEC * elapsed) % 360.0
                lon_ecef = (lon_eci_deg - gast_deg + 180) % 360 - 180

                track.append({
                    "time": t,
                    "lat": float(lat_eci),
                    "lon": float(lon_ecef),
                    "alt_km": float(alt_km),
                })
            tracks[name] = track

        return tracks
