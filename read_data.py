#!/usr/bin/env python
"""Step 1 - load, validate and diagnose the HUE data; build the modelling table.

HUE (Makonin, 2019; Harvard Dataverse doi:10.7910/DVN/N3HGRN) has hourly
electricity consumption of residential customers of BC Hydro (Canada), the
weather of the nearest station and a summary table of the houses.

This script:
  1. optionally downloads the dataset from Harvard Dataverse (--download);
  2. checks that every file has the documented columns;
  3. writes a per-house diagnostic (period, coverage, missing hours, DST
     duplicates, zeros, outliers) to results/tables/;
  4. builds data/processed/dataset.csv.gz: one row per house and hour, with the
     target (energy_kWh) and features known --horizon hours in advance.

Only deterministic or strictly backward-looking steps happen here (lags never
shorter than the horizon). Imputation, scaling and encoding are fitted inside
each training fold by run_models.py.

Expected files in data/raw/ (any sub-folder; .csv or .tab):
  Residential_<id>.csv, Weather_YVR.csv, Weather_WYJ.csv, Holidays.csv,
  All_Residential.txt.  Solar.csv is simulated (PVWatts) and is ignored.

Examples:
    python read_data.py --download          # first time: fetch from Dataverse
    python read_data.py                     # day-ahead, observed weather
    python read_data.py --weather lagged    # only weather known at forecast time
    python read_data.py --horizon 1         # hour-ahead
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from hue import config, data  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=config.DATA_RAW,
                   help="folder with the HUE files (default: data/raw)")
    p.add_argument("--download", action="store_true",
                   help="download the dataset ZIP from Harvard Dataverse into --raw-dir")
    p.add_argument("--horizon", type=int, default=config.HORIZON_H,
                   help="forecast horizon in hours; lags are never shorter (default: 24)")
    p.add_argument("--weather", choices=["observed", "lagged", "none"], default="observed",
                   help="observed: weather at the target hour (perfect-forecast proxy); "
                        "lagged: weather known at forecast time; none: no weather")
    p.add_argument("--houses", type=int, nargs="+", default=None,
                   help="use only these house ids (default: all)")
    return p.parse_args()


def _get(url: str) -> bytes:
    # Dataverse refuses the default Python user agent, so send our own.
    req = urllib.request.Request(url, headers={"User-Agent": "hue-forecast-219044/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def download(raw_dir: Path):
    """Fetch every file of the latest HUE version, one by one, in its original format.

    The single-ZIP endpoint of Dataverse often times out for this dataset, so
    files are requested individually. The simulated Solar file is skipped.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    info = json.loads(_get(config.DATAVERSE_API_URL))["data"]["latestVersion"]
    print(f"HUE version {info['versionNumber']}.{info['versionMinorNumber']} "
          f"({info['releaseTime'][:10]}) - {len(info['files'])} files")
    for f in info["files"]:
        df = f["dataFile"]
        label = f["label"]
        if label.startswith("Solar"):
            continue
        name = Path(label).stem + (".csv" if df.get("originalFileFormat") == "text/csv"
                                   else Path(label).suffix)
        target = raw_dir / name
        if target.exists():
            continue
        target.write_bytes(_get(config.DATAVERSE_FILE_URL.format(id=df["id"])))
        print(f"  {name}")
    (raw_dir / "DATAVERSE_VERSION.json").write_text(json.dumps(
        {"doi": config.DATASET_DOI, "version": f"{info['versionNumber']}."
         f"{info['versionMinorNumber']}", "release": info["releaseTime"],
         "license": info.get("termsOfUse", "")}, indent=2))


def main():
    args = parse_args()
    if args.download:
        download(args.raw_dir)

    houses = data.house_files(args.raw_dir)
    if args.houses:
        houses = {h: p for h, p in houses.items() if h in args.houses}
    meta_files = data.find_files(args.raw_dir, "All_Residential")
    meta_files += sorted(Path(args.raw_dir).rglob("All_Residential.txt"))
    if not houses or not meta_files:
        sys.exit(f"HUE files not found in {args.raw_dir}. Run `python read_data.py --download` "
                 f"or place the Dataverse files there (see README).")

    meta = data.load_metadata(meta_files[0]).set_index("house")
    hol_files = data.find_files(args.raw_dir, "Holidays")
    holidays = data.load_holidays(hol_files[0] if hol_files else None)
    weather = {}
    for p in data.find_files(args.raw_dir, "Weather_*"):
        station = p.stem.split("_", 1)[1]
        weather[station] = data.load_weather(p)

    problems = []
    for p in houses.values():
        problems += data.validate_columns(data.read_table(p), config.ENERGY_COLUMNS, p.name)
    for st in weather:
        p = data.find_files(args.raw_dir, f"Weather_{st}")[0]
        problems += data.validate_columns(data.read_table(p), config.WEATHER_COLUMNS, p.name)
    if not hol_files:
        problems.append("Holidays file not found: is_holiday will be 0 everywhere")
    for msg in problems:
        print("WARNING:", msg)

    frames, diag = [], []
    for house, path in houses.items():
        energy, info = data.load_energy(path)
        diag.append(data.diagnose_house(house, energy, info))
        m = meta.loc[house] if house in meta.index else None
        station = m["region"] if m is not None and isinstance(m["region"], str) else "YVR"
        if m is None or not isinstance(m["region"], str):
            print(f"WARNING: house {house} has no region in the summary table; using YVR weather")
        frames.append(data.house_features(house, energy, weather.get(station), holidays, m,
                                          horizon=args.horizon, weather_mode=args.weather))
    dataset = pd.concat(frames, ignore_index=True)

    config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    diag = pd.DataFrame(diag)
    diag.to_csv(config.RESULTS_TABLES / "data_diagnostics_houses.csv", index=False)
    meta.reset_index().to_csv(config.RESULTS_TABLES / "house_metadata.csv", index=False)

    numeric, nominal = data.feature_columns(args.weather, args.horizon)
    dataset.to_csv(config.PROCESSED_FILE, index=False)
    summary = {
        "houses": len(houses), "rows_modelling_table": len(dataset),
        "hours_with_data": int(diag["hours_with_data"].sum()),
        "missing_hours": int(diag["missing_hours"].sum()),
        "dst_duplicates": int(diag["dst_duplicates"].sum()),
        "weather_missing_share": {
            st: w[config.WEATHER_NUMERIC].isna().mean().round(4).to_dict()
            for st, w in weather.items()},
        "features_missing_share": dataset[numeric + nominal].isna().mean().round(4).to_dict(),
        "target_kWh": dataset[config.TARGET].describe().round(4).to_dict(),
        "schema_problems": problems,
    }
    (config.RESULTS_TABLES / "data_diagnostics.json").write_text(
        json.dumps(summary, indent=2, default=str))
    config.PROCESSED_META.write_text(json.dumps({
        "horizon_h": args.horizon, "weather_mode": args.weather,
        "numeric_features": numeric, "nominal_features": nominal,
        "rows": len(dataset), "houses": sorted(houses), "source": config.CITATION,
    }, indent=2))

    print(diag[["house", "first", "last", "coverage", "missing_hours", "dst_duplicates",
                "mean_kWh"]].to_string(index=False))
    print(f"\n{len(houses)} houses, {len(dataset)} modelling rows "
          f"(horizon {args.horizon} h, weather={args.weather})")
    print(f"Wrote {config.PROCESSED_FILE.relative_to(config.ROOT)} and "
          f"results/tables/data_diagnostics*.{{json,csv}}, house_metadata.csv")


if __name__ == "__main__":
    main()
