# Data

## Source

The files in `raw/` were downloaded from the NASA POWER Project
(Prediction of Worldwide Energy Resources), daily temporal resolution,
for the period 1984-01-01 to 2024-01-01. Each file holds one city.

| Variable | Description | Unit |
|---|---|---|
| T2M | Mean air temperature at 2 m (variable analyzed in the manuscript) | °C |
| T2M_MAX | Maximum air temperature at 2 m | °C |
| T2M_MIN | Minimum air temperature at 2 m | °C |
| RH2M | Relative humidity at 2 m | % |
| PRECTOTCORR | Bias-corrected precipitation | mm/day |
| WS2M | Wind speed at 2 m | m/s |
| WD2M | Wind direction at 2 m | degrees |

Only T2M is used in the analyses. The other variables are kept so that the
files are identical to the original downloads.

Acknowledgment requested by NASA POWER: *"The data were obtained from the
National Aeronautics and Space Administration (NASA) Langley Research Center
(LaRC) Prediction of Worldwide Energy Resource (POWER) Project funded through
the NASA Earth Science/Applied Science Program."*

## What each file represents

POWER meteorological variables come from the **MERRA-2 reanalysis**, on a
0.5° × 0.625° grid. A file therefore represents the grid cell that contains
the city coordinates, not an in situ weather station. The header of each
file reports the mean elevation of that cell, listed in `stations.csv`
(`cell_elevation_m`).

Two consequences matter for the interpretation of the results:

1. **Ambato and Riobamba share the same MERRA-2 cell** (`grid_cell`
   177_162). Their files are identical, so the dataset contains 21
   independent series, not 22.
2. **Cell elevation can differ strongly from city elevation** in the Andes
   and in the Andean foothills. For example, the cell of Tena (Amazon
   region) has a mean elevation of 2495 m and a mean T2M of 12.6 °C, which
   corresponds to Andean conditions. Cities in this situation should be
   interpreted as representing their cell, not the city itself.

## Files

- `raw/*.csv`: original POWER files (15 header lines, then daily values).
- `raw/inamhi_yearbooks/inamhi_monthly.csv`: monthly means of the maximum,
  minimum and mean temperature of each station (`tmax`, `tmin`, `tmean`, °C),
  extracted from the public
  [meteorological yearbooks of INAMHI](https://servicios.inamhi.gob.ec/anuarios-metereologicos/),
  1994 to 2014, with `scripts/station_comparison/extract_inamhi_yearbooks.py`.
  Empty when the yearbook has no value or an inconsistent one. The 2014
  yearbook has integer values and is not used in the article.
- `raw/inamhi_yearbooks/inamhi_coordinates.csv`: latitude, longitude and
  elevation (m) in the same yearbooks. The elevation is 0 when unknown.
- `raw/inamhi_daily/`: daily means of the INAMHI stations. **Not in the
  repository**: they must be requested from INAMHI and prepared with
  `scripts/station_comparison/prepare_inamhi_daily.py`.
- `indices/oni.ascii.txt`: Oceanic Niño Index of the NOAA Climate Prediction
  Center, <https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt>.
- `indices/ersst.v5.pdo.dat`: Pacific Decadal Oscillation index of NOAA NCEI,
  based on ERSST v5,
  <https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat>.
  Both were downloaded on 2026-12-23. NOAA revises past values.
- `map/countries.geojson`: outlines of Ecuador, Colombia and Peru, from the
  country layer distributed with QGIS, derived from Natural Earth (public domain)
  (`world_map.gpkg`). Used only to draw the map.
- `stations.csv`: station, physiographic region (added by hand),
  coordinates, grid cell identifier and elevation, period and mean of each
  configured variable. Rebuilt by `make stations`, which keeps the region
  column.
