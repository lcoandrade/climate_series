"""Air temperature of stations in Ecuador from NOAA Global Hourly (ISD), public copy on AWS.

    uv run python scripts/station_comparison/download_noaa_hourly.py [output_dir] [first_year] [last_year]

Outputs:
  noaa_stations.csv            stations with any data in the period
  noaa_temperature.csv.gz      temperature (degC) at 07, 13 and 19 h local time (UTC-5, also used for Galapagos)
  noaa_coverage.csv            days per year with the three readings

Fixed hours are used because the number of observations per day changed over
time: the mean of all the readings of a day would create an artificial trend.
"""
import io, sys, time, urllib.error, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

BUCKET = "https://noaa-global-hourly-pds.s3.amazonaws.com/"
STATION_LIST = "https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

def download(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return r.read()
        except urllib.error.URLError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def list_keys(year, ids):
    keys, token = [], None
    while True:
        q = {"list-type": 2, "prefix": f"{year}/84"}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(download(BUCKET + "?" + urllib.parse.urlencode(q)))
        keys += [k.text for k in root.findall("s:Contents/s:Key", NS)]
        token = root.findtext("s:NextContinuationToken", namespaces=NS)
        if not token:
            return [k for k in keys if k[5:16] in ids]

def read_key(key):
    d = pd.read_csv(io.BytesIO(download(BUCKET + key)), usecols=["DATE", "TMP"], dtype=str)
    tq = d.TMP.str.split(",", expand=True)
    t, utc = pd.to_numeric(tq[0], errors="coerce") / 10, pd.to_datetime(d.DATE)
    # 2/3/6/7 = suspect or erroneous; only observations within 5 min of the full hour
    ok = (t < 60) & ~tq[1].isin(list("2367")) & ((utc.dt.minute <= 5) | (utc.dt.minute >= 55))
    loc = (utc - pd.Timedelta(hours=5)).dt.round("h")
    r = pd.DataFrame({"id": key[5:16], "date": loc.dt.normalize(), "h": loc.dt.hour, "t": t})[ok]
    return r[r.h.isin([7, 13, 19])]

def main(output_dir=".", first=1984, last=2024):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    est = pd.read_csv(io.BytesIO(download(STATION_LIST)), dtype=str)
    est = est[est.CTRY == "EC"].assign(id=lambda x: x.USAF + x.WBAN)
    with ThreadPoolExecutor(16) as ex:
        keys = sum(ex.map(lambda a: list_keys(a, set(est.id)), range(int(first), int(last) + 1)), [])
        obs = pd.concat(ex.map(read_key, keys))
    t = obs.groupby(["id", "date", "h"]).t.mean().unstack().rename(columns=lambda h: f"t{h:02d}")
    t.round(2).to_csv(output_dir / "noaa_temperature.csv.gz")
    c = t.dropna().reset_index()
    c.groupby(["id", c.date.dt.year]).size().unstack(fill_value=0).to_csv(output_dir / "noaa_coverage.csv")
    est[est.id.isin(t.index.get_level_values(0))][["id", "STATION NAME", "ICAO", "LAT", "LON", "ELEV(M)"]].to_csv(
        output_dir / "noaa_stations.csv", index=False)

if __name__ == "__main__":
    main(*sys.argv[1:])
