"""
prepare_event.py — command-line wrapper around derive_event_maps.py.

Expects you've already converted your raw TIGGE GRIB2 downloads into
combined-member .npy arrays (see the note at the bottom of this docstring
for why that conversion step isn't automated here), and already ran
rasterize_district_cells.py to get event_cells.npy.

USAGE:
    python prepare_event.py \
        --event-id 01_amphan_2020 \
        --ensemble-tp raw/amphan_tp_members.npy \
        --ensemble-t2m raw/amphan_t2m_members.npy \
        --ensemble-olr raw/amphan_olr_members.npy \
        --clim-dir ../data/imdaa_clim \
        --observed-olr-nc raw/amphan_insat_olr.nc \
        --as-of 2020-05-19T00:00:00 \
        --event-cells calibration_data/01_amphan_2020/event_cells.npy \
        --output-dir calibration_data

NOTE ON THE GRIB2 -> .npy CONVERSION STEP (not done by this script):
TIGGE data comes down as GRIB2. The conversion to a combined
(n_members, n_time, 117, 117) array needs: (1) cfgrib/xarray to open each
member's GRIB2 file, (2) regridding from the source model's native grid to
this project's 0.25 deg India grid (xarray's .interp() to the exact LATS/
LONS this project uses, imported from data_pipeline, is the simplest
correct approach), (3) stacking NEPS-G's members and GEFS's members along
one member axis. This isn't automated here because TIGGE's exact
variable-naming and grid conventions are worth confirming against your
actual downloaded files rather than a conversion script written without
ever having seen one — get one real GRIB2 file, open it with
`xarray.open_dataset(path, engine="cfgrib")`, inspect `.data_vars` and
`.coords` yourself, and confirm before writing the batch conversion.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_pipeline import load_imdaa_clim_spread
from derive_event_maps import derive_event_maps


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event-id", required=True)
    ap.add_argument("--ensemble-tp", required=True, help="(n_members, n_time, 117, 117) .npy")
    ap.add_argument("--ensemble-t2m", required=True)
    ap.add_argument("--ensemble-olr", required=True, help="Forecast OLR per member, NOT observed OLR")
    ap.add_argument("--clim-dir", default="../data/imdaa_clim",
                     help="Directory with clim_spread_tp.npy / _t2m.npy / _olr.npy "
                          "(one-time precompute, shared across all events)")
    ap.add_argument("--observed-olr-nc", required=True,
                     help="NetCDF with 'OLR' data var and 'time' coord — real MOSDAC/"
                          "INSAT imagery, used for the observation-gap calculation")
    ap.add_argument("--as-of", required=True, help="ISO 8601 timestamp, e.g. 2020-05-19T00:00:00")
    ap.add_argument("--event-cells", required=True,
                     help=".npy from rasterize_district_cells.py")
    ap.add_argument("--output-dir", default="calibration_data")
    args = ap.parse_args()

    ensemble_tp = np.load(args.ensemble_tp)
    ensemble_t2m = np.load(args.ensemble_t2m)
    ensemble_olr = np.load(args.ensemble_olr)
    clim_spread = load_imdaa_clim_spread(args.clim_dir)
    observed_olr_ds = xr.open_dataset(args.observed_olr_nc)
    as_of = datetime.fromisoformat(args.as_of)
    event_cells = [tuple(c) for c in np.load(args.event_cells)]

    derive_event_maps(
        event_id=args.event_id,
        ensemble_tp=ensemble_tp,
        ensemble_t2m=ensemble_t2m,
        ensemble_olr=ensemble_olr,
        clim_spread=clim_spread,
        observed_olr_ds=observed_olr_ds,
        as_of=as_of,
        event_cells=event_cells,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
