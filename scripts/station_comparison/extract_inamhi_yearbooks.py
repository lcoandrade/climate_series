"""Monthly mean temperature (maximum, minimum, mean) from the INAMHI meteorological yearbooks.

    uv run python scripts/station_comparison/extract_inamhi_yearbooks.py pdf_dir [output_dir]

Outputs, in data/raw/inamhi_yearbooks/ by default:
  inamhi_monthly.csv       code, station, year, month, tmax, tmin, tmean
  inamhi_coordinates.csv   code, latitude, longitude, elevation (yearbooks of 2011, 2005, 2002 and 1998, in
                           this order; the older ones have wrong longitudes for Inguincho and El Labrado)

Requires pdftotext (poppler). The PDF files must be named YYYY.pdf and come from
https://servicios.inamhi.gob.ec/anuarios-metereologicos/
Months without the three means, or with inconsistent values, are left empty.
The 2014 yearbook gives integer values, without decimals.
"""
import re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from common import YEARBOOKS

MONTHS = ["ENERO", "FEBRERO", "MARZO", "ABRIL", "MAYO", "JUNIO", "JULIO", "AGOSTO",
         "SEPTIEMBRE", "OCTUBRE", "NOVIEMBRE", "DICIEMBRE"]
NUM = re.compile(r"\d+(?:[.,]\d+)?")

def center(m):
    return (m.start() + m.end()) / 2

def triplet(toks, xs):
    """Maximum, minimum and mean are three consecutive numbers. Among the consistent triplets, keep the one closest to the columns."""
    best, cost = (None, None, None), 60
    for t in zip(toks, toks[1:], toks[2:]):
        mx, mn, md = (float(n.group().replace(",", ".")) for n in t)
        c = sum(abs(center(n) - x) for n, x in zip(t, xs))
        if mn < md < mx and 2 < mx - mn < 25 and abs(md - (mx + mn) / 2) < 3 and c < cost:
            best, cost = (mx, mn, md), c
    return best

# "M001  INGUINCHO  0° 15' 30" N  78° 24' 3" W" in the list of stations
COORDINATES = re.compile(r"\s*(M\w{3,4})\s+\S.*?(\d+)\s*[°º]\s*(\d+)\s*'\s*(\d+)\s*\"\s*([NS])"
                         r"\s+(\d+)\s*[°º]\s*(\d+)\s*'\s*(\d+)\s*\"\s*W\s+(\d+)\b")

def normalize(code):
    """Some yearbooks write M001 as M0001."""
    return re.sub(r"^M0(\d{3})$", r"M\1", code)

def pdf_text(pdf):
    return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, check=True).stdout.decode("utf8", "replace")

def coordinates(texts):
    """Decimal coordinates and elevation in m. The first text that has a station is used."""
    found = {}
    for text in texts:
        for l in text.split("\n"):
            m = COORDINATES.match(l)
            if m and (code := normalize(m[1])) not in found:
                d = [int(m[i]) for i in (2, 3, 4, 6, 7, 8)]
                found[code] = ((d[0] + d[1] / 60 + d[2] / 3600) * (1 if m[5] == "N" else -1),
                               -(d[3] + d[4] / 60 + d[5] / 3600), int(m[9]))
    return pd.DataFrame([(c, *xy) for c, xy in found.items()], columns=["code", "latitude", "longitude", "elevation"])

def extract(pdf):
    text = pdf_text(pdf)
    lines, rows, est, cols = text.replace("\f", "\n").split("\n"), [], None, None
    for i, l in enumerate(lines):
        if "TEMPERATURA DEL AIRE A LA SOMBRA" in l:
            est = cols = None
            for a in reversed(lines[max(0, i - 6):i]):
                m = re.match(r"\s*(M[0-9A-Z]{3,4})\s+(\S.*?)(?:\s{3,}.*)?$", a)
                if m:
                    est = m.group(1), m.group(2).strip()
                    break
        elif est and cols is None and "Mensual" in l and len(re.findall("M[áa]xima", l)) >= 2:
            c = [(m.group(), center(m)) for m in re.finditer(r"\S+", l)]
            j = next(k for k, (p, _) in enumerate(c) if p == "Mensual")
            cols = [x for _, x in c]
            target = {"tmax": j - 2, "tmin": j - 1, "tmean": j}
        elif "EVAPORACION" in l:
            est = None
        elif est and cols:
            m = re.match(r"\s*\*?\s*(" + "|".join(MONTHS) + r")\b", l)
            if m:
                toks = list(NUM.finditer(l, m.end()))
                values = triplet(toks, [cols[target[k]] for k in ("tmax", "tmin", "tmean")])
                rows.append({"code": est[0], "station": est[1], "year": int(pdf.stem), "month": MONTHS.index(m.group(1)) + 1,
                              **dict(zip(("tmax", "tmin", "tmean"), values))})
    return rows

if __name__ == "__main__":
    with ThreadPoolExecutor() as ex:
        d = pd.DataFrame(sum(ex.map(extract, sorted(Path(sys.argv[1]).glob("*.pdf"))), []))
    d["code"] = d.code.map(normalize)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else YEARBOOKS
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "inamhi_monthly.csv", index=False)
    lists = [Path(sys.argv[1]) / f"{y}.pdf" for y in (2011, 2005, 2002, 1998)]
    coordinates(pdf_text(p) for p in lists if p.exists()).round(4).to_csv(out / "inamhi_coordinates.csv", index=False)
