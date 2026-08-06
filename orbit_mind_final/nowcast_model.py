"""
nowcast_model.py — AI precipitation nowcaster for ORBIT-MIND.

Wraps inference from GraphCast (Google DeepMind, Lam et al., Science 2023)
to produce 6-hour accumulated precipitation forecasts and per-cell
uncertainty estimates over India's 0.25° grid.

WHY GRAPHCAST, NOT PANGU-WEATHER
---------------------------------
Pangu-Weather (Microsoft/Huawei) does not output precipitation. Its surface
variables are u10m, v10m, t2m, and MSLP only (Bi et al., Nature 2023).
GraphCast explicitly outputs total_precipitation_6hr on the same 0.25° ERA5
grid that ORBIT-MIND uses, making it the correct choice for this module.

Reference:
  Lam et al. (2023). Learning skillful medium-range global weather forecasting.
  Science, 382(6677), 1416-1421. https://doi.org/10.1126/science.adi2336
  Served via: Open-Meteo (https://open-meteo.com), model=gfs_graphcast025 —
  this module does not train, fine-tune, or host GraphCast itself; it
  consumes DeepMind's model output as served by Open-Meteo's free API.

TWO MODES
---------
real:
    Fetches DeepMind's operational GraphCast forecast (GraphCast run on GFS
    initial conditions) via Open-Meteo's free, no-API-key JSON endpoint —
    see data_pipeline.py::fetch_graphcast_openmeteo(). This is the pragmatic
    substitute for self-hosting GraphCast: self-hosting requires JAX, a
    ~1GB checkpoint, an ERA5/IMDAA input-preparation pipeline, and is
    GPU-preferred for practical inference speed — not hackathon-feasible in
    the time available. Open-Meteo serves the same model's real output with
    none of that infrastructure, at the cost of being a point API rather
    than a bulk grid download (see data_pipeline.py for the batching this
    requires). Requires only network access to api.open-meteo.com; no
    weights, no GPU, no jax.

demo:
    Generates a synthetic precipitation field without any model checkpoint.
    Spatial structure is driven by orographic climatology (Western Ghats,
    NE India, Himalayan foothills), calendar month (monsoon scaling), and
    ensemble spread (high-spread cells get amplified variability). This is
    NOT physically meaningful — every output is labelled synthetic and
    run_summary.json carries a "nowcaster_mode: synthetic_demo" flag.
    Suitable for CI, development, and hackathon demos where model weights
    are not yet available.

OUTPUTS
-------
nowcast_precip:      (N_LAT, N_LON) float32
    6h accumulated precipitation in mm. NaN over ocean.

nowcast_uncertainty: (N_LAT, N_LON) float32  — feeds w9 in ops_calculator
    Per-cell uncertainty normalized to [0, 1]. NaN over ocean.
    When ensemble_mean_precip is supplied: uncertainty = normalized
    |GraphCast - NEPS-G| disagreement. Where AI and physics strongly
    disagree, the twin flags that cell as highest observation priority
    because neither model agrees on what is about to happen.
    Without ensemble_mean_precip: estimated from internal model spread
    (real) or synthetic variability (demo).

USAGE
-----
    from nowcast_model import PrecipNowcaster
    nc = PrecipNowcaster(mode="demo")
    precip, uncertainty = nc.forecast(month=7, ensemble_spread=spread_map)

    # With ensemble disagreement (recommended for w9):
    precip, uncertainty = nc.forecast(
        month=7,
        ensemble_spread=spread_map,
        ensemble_mean_precip=neps_g_precip,
    )
"""

import warnings
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from data_pipeline import (
    INDIA_LAT_MIN, INDIA_LAT_MAX,
    INDIA_LON_MIN, INDIA_LON_MAX,
    N_LAT, N_LON, LATS, LONS, LAND_MASK,
    fetch_graphcast_openmeteo,
)


# ── Orographic climatology centres ───────────────────────────────────────────
# (lat_centre, lon_centre, sigma_degrees) — five heavy-rainfall regimes
# used in demo mode to anchor synthetic precipitation in the right places.
_ORO_CENTRES = [
    (12.0, 76.5, 3.5),   # Western Ghats — Karnataka / Kerala coast
    (25.5, 91.5, 2.5),   # NE India — Meghalaya / Assam (Cherrapunji)
    (27.0, 83.5, 4.0),   # Eastern Himalayan foothills / Bihar-Nepal Terai
    (30.5, 78.5, 2.0),   # Uttarakhand / Garhwal Himalaya
    (20.5, 85.5, 2.5),   # Odisha / northern Bay of Bengal coastal exposure
]

# Monsoon intensity by calendar month (1=Jan … 12=Dec).
# Peaks Jul–Aug; near-zero Dec–Feb. Used to scale demo precipitation.
_MONSOON_SCALE = np.array(
    [0.05, 0.05, 0.10, 0.15, 0.30, 0.70,
     1.00, 0.95, 0.70, 0.35, 0.10, 0.05],
    dtype=np.float32,
)

# Maximum plausible 6h precipitation (mm) at peak monsoon over heavy-rainfall
# zones (Western Ghats Jul–Aug can exceed 100mm/6h in extreme events).
_MAX_PRECIP_MM = 80.0


class PrecipNowcaster:
    """
    6-hour precipitation nowcaster wrapping GraphCast inference.

    Produces (nowcast_precip, nowcast_uncertainty) over India's 0.25° grid.
    The uncertainty output is designed as the w9 input for ops_calculator.py:
    high uncertainty = AI nowcaster and NEPS-G ensemble strongly disagree =
    the twin doesn't know what is about to happen = observation priority high.

    Parameters
    ----------
    mode : str
        "demo" (default) — synthetic output, no network required.
        "real"           — fetches real GraphCast output from Open-Meteo's
                           free API (see data_pipeline.py). Requires network
                           access to api.open-meteo.com; no weights, no GPU.
    data_dir : str | None
        Directory used to cache the Open-Meteo response between runs
        (graphcast_openmeteo_latest.npy) and to check for a pre-fetched
        cache file. Only used when mode="real".
    """

    def __init__(
        self,
        mode: str = "demo",
        data_dir: Optional[str] = None,
    ):
        if mode not in ("demo", "real"):
            raise ValueError(f"mode must be 'demo' or 'real', got {mode!r}")

        self.mode = mode
        self.data_dir = data_dir
        self._last_fetch_status = {}   # populated per-call in real mode;
                                        # summary() reports this, not a
                                        # static claim about self.mode
        self._oro_map = self._build_oro_map()   # built once at init

    # ── Orographic prior ──────────────────────────────────────────────────────

    def _build_oro_map(self) -> np.ndarray:
        """
        Static orographic precipitation weight map for India.
        Sum of Gaussian kernels centred on the five heavy-rainfall regimes.
        Returns (N_LAT, N_LON) float32 in [0, 1] over land, NaN over ocean.
        """
        lon_grid, lat_grid = np.meshgrid(LONS, LATS)  # both (N_LAT, N_LON)
        oro = np.zeros((N_LAT, N_LON), dtype=np.float32)

        for lat_c, lon_c, sigma in _ORO_CENTRES:
            dist2 = ((lat_grid - lat_c) / sigma) ** 2 + \
                    ((lon_grid - lon_c) / sigma) ** 2
            oro += np.exp(-0.5 * dist2)

        oro = np.where(LAND_MASK, oro, np.nan)
        land_vals = oro[LAND_MASK]
        if land_vals.size > 0 and land_vals.max() > 0:
            oro[LAND_MASK] = land_vals / land_vals.max()

        return oro.astype(np.float32)

    # ── Public API ────────────────────────────────────────────────────────────

    def forecast(
        self,
        month: int,
        ensemble_spread: np.ndarray,
        ensemble_mean_precip: Optional[np.ndarray] = None,
        rng_seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a 6h precipitation nowcast and per-cell uncertainty estimate.

        Parameters
        ----------
        month : int (1–12)
            Calendar month. Controls monsoon scaling in demo mode.
        ensemble_spread : (N_LAT, N_LON) float32
            Normalized ensemble spread from ensemble_state.py. Seeds
            spatial variability in demo mode; used for w9 comparison
            in real mode.
        ensemble_mean_precip : (N_LAT, N_LON) float32 | None
            NEPS-G/GEFS ensemble mean precipitation (mm/6h). When supplied,
            uncertainty = normalized |nowcast - ensemble_mean|. This is the
            correct w9 input — where AI and physics strongly disagree, the
            twin has lowest confidence and highest observation need. If None,
            uncertainty is estimated from synthetic variability (demo) or
            internal model spread (real).
        rng_seed : int | None
            Seed for reproducibility in demo mode. Production: leave None.

        Returns
        -------
        nowcast_precip : (N_LAT, N_LON) float32
            6h accumulated precipitation in mm. NaN over ocean.
        nowcast_uncertainty : (N_LAT, N_LON) float32
            Normalized [0, 1] uncertainty. NaN over ocean. → feeds w9.
        """
        if not (1 <= month <= 12):
            raise ValueError(f"month must be 1–12, got {month}")
        if ensemble_spread.shape != (N_LAT, N_LON):
            raise ValueError(
                f"ensemble_spread must be ({N_LAT}, {N_LON}), "
                f"got {ensemble_spread.shape}"
            )

        if self.mode == "real":
            return self._forecast_real(ensemble_mean_precip, ensemble_spread)
        return self._forecast_demo(
            month, ensemble_spread, ensemble_mean_precip, rng_seed
        )

    # ── Demo mode ─────────────────────────────────────────────────────────────

    def _forecast_demo(
        self,
        month: int,
        ensemble_spread: np.ndarray,
        ensemble_mean_precip: Optional[np.ndarray],
        rng_seed: Optional[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Synthetic 6h precipitation + uncertainty for demo / CI use.

        Spatial structure: orographic prior × monsoon scale + spread-driven
        noise smoothed to ~150km decorrelation length.
        NOT physically meaningful. Marked synthetic in all output files.
        """
        warnings.warn(
            "[nowcast_model] DEMO mode: precipitation field is synthetic. "
            "Label all downstream outputs accordingly.",
            UserWarning,
            stacklevel=3,
        )

        rng = np.random.default_rng(rng_seed)
        intensity = _MONSOON_SCALE[month - 1]          # scalar in [0.05, 1.0]

        # ── Base precipitation field ───────────────────────────────────────
        base = self._oro_map * intensity * _MAX_PRECIP_MM   # (N_LAT, N_LON)

        # ── Spread-driven noise (+ve only, spatially correlated) ──────────
        spread_land = np.where(LAND_MASK, ensemble_spread, 0.0)
        spread_land = np.nan_to_num(spread_land, nan=0.0).astype(np.float32)

        noise = rng.standard_normal((N_LAT, N_LON)).astype(np.float32)
        # σ=5 cells ≈ 5 × 28km ≈ 140km decorrelation — typical mesoscale
        noise_smooth = gaussian_filter(noise, sigma=5.0)
        noise_std = float(np.std(noise_smooth)) or 1.0
        noise_smooth /= noise_std    # unit standard deviation

        # Amplify variability in high-spread cells
        perturbation = spread_land * intensity * 20.0 * noise_smooth
        precip = np.clip(base + perturbation, 0.0, _MAX_PRECIP_MM)
        precip = np.where(LAND_MASK, precip, np.nan).astype(np.float32)

        # ── Uncertainty field ──────────────────────────────────────────────
        uncertainty = self._uncertainty_field(precip, spread_land, ensemble_mean_precip)
        return precip, uncertainty

    def _uncertainty_field(
        self,
        precip: np.ndarray,
        spread_land: np.ndarray,
        ensemble_mean_precip: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Shared uncertainty calculation used by both demo and real mode, so
        real mode benefits from the same tested disagreement logic instead
        of a second, divergent implementation.

        Primary path (ensemble_mean_precip supplied): normalized
        |nowcast − ensemble_mean| disagreement — this is the correct w9
        input described in the module docstring. Fallback (no ensemble
        mean available): spread-weighted, orography-discounted estimate.
        """
        if ensemble_mean_precip is not None:
            ens_land = np.nan_to_num(ensemble_mean_precip, nan=0.0)
            precip_land = np.nan_to_num(precip, nan=0.0)
            disagreement = np.abs(precip_land - ens_land)
            land_vals = disagreement[LAND_MASK]
            # Normalise by 95th percentile to avoid single-cell outlier
            # compressing the rest of the map to near-zero
            p95 = float(np.percentile(land_vals, 95)) if land_vals.size else 1.0
            p95 = max(p95, 1e-6)
            uncertainty = np.clip(disagreement / p95, 0.0, 1.0)
        else:
            # Fallback: high uncertainty where ensemble spread is high AND
            # orographic signal is weak (climatology gives no guidance either)
            oro_land = np.nan_to_num(self._oro_map, nan=0.0)
            uncertainty = spread_land * (1.0 - oro_land)
            u_land = uncertainty[LAND_MASK]
            u_max = float(u_land.max()) if u_land.size and u_land.max() > 0 else 1.0
            uncertainty = np.clip(uncertainty / u_max, 0.0, 1.0)

        return np.where(LAND_MASK, uncertainty, np.nan).astype(np.float32)

    # ── Real mode (Open-Meteo GraphCast) ──────────────────────────────────────

    def _forecast_real(
        self,
        ensemble_mean_precip: Optional[np.ndarray],
        ensemble_spread: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Real GraphCast inference via Open-Meteo (see data_pipeline.py::
        fetch_graphcast_openmeteo). Uncertainty reuses the same
        |nowcast − ensemble_mean| disagreement logic as demo mode.

        Deliberately does NOT catch a total fetch failure and silently
        return demo-quality data under a "real" label — that would
        reintroduce the exact overclaim this whole project was built to
        eliminate. A total failure raises RuntimeError; the caller
        (run_pipeline.py) decides whether to hard-stop or explicitly fall
        back to mode="demo" and label the run accordingly.
        """
        precip = fetch_graphcast_openmeteo(
            data_dir=self.data_dir,
            status_out=self._last_fetch_status,
        )
        if precip is None:
            status = self._last_fetch_status.get("graphcast_precip", "unreachable")
            raise RuntimeError(
                f"GraphCast real-mode fetch failed (status={status!r}). "
                f"Open-Meteo's API was unreachable or returned no usable data "
                f"for any land cell. This is not a NotImplementedError — the "
                f"integration is real and wired; this run's live fetch failed. "
                f"Fall back to mode='demo' explicitly and label the run "
                f"accordingly, rather than treating this as a normal path."
            )

        spread_land = np.zeros((N_LAT, N_LON), dtype=np.float32)
        if ensemble_spread is not None:
            spread_land = np.where(LAND_MASK, ensemble_spread, 0.0)
            spread_land = np.nan_to_num(spread_land, nan=0.0).astype(np.float32)

        uncertainty = self._uncertainty_field(precip, spread_land, ensemble_mean_precip)
        return precip, uncertainty

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """
        Dict describing nowcaster state. Written to run_summary.json by
        run_pipeline.py so judges can see at a glance whether the run
        used real GraphCast inference or the synthetic demo fallback.
        """
        fetch_status = self._last_fetch_status.get("graphcast_precip")
        return {
            "nowcaster_mode":   self.mode,
            "model_backend":    "GraphCast via Open-Meteo (gfs_graphcast025)"
                                if self.mode == "real" else "synthetic_demo",
            "model_reference":  "Lam et al. (2023), Science 382(6677), 1416-1421 "
                                "— served by Open-Meteo (open-meteo.com), not "
                                "self-hosted",
            "output_variables": ["precip_6h_mm", "nowcast_uncertainty_normalized"],
            "grid":             f"{N_LAT}×{N_LON} at 0.25° over India "
                                f"({INDIA_LAT_MIN}–{INDIA_LAT_MAX}°N, "
                                f"{INDIA_LON_MIN}–{INDIA_LON_MAX}°E)",
            "trained_on":       "ERA5 1979–2018 (GraphCast, per Lam et al. 2023)"
                                if self.mode == "real" else "N/A — synthetic",
            "data_dir":         str(self.data_dir) if self.data_dir else "N/A",
            # Honest per-run status, not a static claim derived from self.mode:
            # this is None until forecast() has actually been called once in
            # real mode, so a fresh instance can't be misread as verified.
            "fetch_status":     fetch_status,
            "failed_cells":     self._last_fetch_status.get("graphcast_precip_failed_cells"),
            "real_mode_ready":  self.mode == "real" and fetch_status == "live",
            "w9_ready":         True,    # uncertainty output always produced
        }
