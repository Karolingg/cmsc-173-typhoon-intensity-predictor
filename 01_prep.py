"""Stage 1: build the labelled sample table from IBTrACS West Pacific best-track data.

Reads:  data/ibtracs.WP.list.v04r01.csv (downloaded from NOAA NCEI if missing)
Writes: data/samples.csv

Source: https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

# TODO
# 1. Download the raw CSV into data/ if it is missing
# 2. Load SID, SEASON, ISO_TIME, LAT, LON, USA_WIND, DIST2LAND, TRACK_TYPE (skip the units row)
# 3. Keep main-track rows at 6-hourly times (00, 06, 12, 18 UTC)
# 4. Drop rows without JTWC wind (USA_WIND)
# 5. Per-storm shifts (groupby SID), past only for features: dw6, dw12, dw24, dlat6, dlon6, month
# 6. Per-storm shift 4 rows ahead for the label: wind and time 24 h later
# 7. Require an exact 24 h gap to the label row
# 8. Keep wind below 100 kt; RI = 1 when the 24 h wind rise is 30 kt or more
# 9. Print row count, storm count and RI rate; save data/samples.csv
