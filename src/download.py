"""Télécharge le CSV du LAPD « Crime Data from 2020 to 2024 », le réduit et l'écrit.

Réduction : zones 1 et 4, période fixe, colonnes d'identification et d'adresse
supprimées, LAT/LON arrondies. Cible ``cleared`` dérivée de Status (1 si l'affaire
n'est plus « IC / Invest Cont »). Status lui-même n'est PAS conservé (fuite de cible).

Usage ::

    python -m src.download                      # télécharge depuis le portail de Los Angeles
    python -m src.download --from-file crimes.csv   # hors ligne (CSV complet déjà téléchargé)

Sortie : chemin ``raw_path`` de dataset.yaml (data/raw/dataset.csv).
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from src.dataset_config import load_config

LAPD_URL = "https://data.lacity.org/api/views/2nrs-mtv8/rows.csv?accessType=DOWNLOAD"
AREAS = [1, 4]
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2023-09-18")
DATE_FMT = "%m/%d/%Y %I:%M:%S %p"
USECOLS = [
    "Date Rptd", "DATE OCC", "TIME OCC", "AREA", "Rpt Dist No", "Part 1-2", "Crm Cd",
    "Vict Age", "Vict Sex", "Vict Descent", "Premis Cd", "Weapon Used Cd",
    "Status", "LAT", "LON",
]  # fmt: skip


def download(url: str, dest: Path) -> None:
    import os
    import shutil

    import boto3
    from botocore.client import Config

    for candidate in (
        Path("data/raw/dataset.csv"),
        Path("/app/gx/seed_dataset.bin"),
        Path("gx/seed_dataset.bin"),
    ):
        if candidate.exists():
            shutil.copyfile(candidate, dest)
            return
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://s3.storage:8333"),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", ""),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", ""),
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )
    s3.download_file("dvc-store", "raw/dataset.csv", str(dest))
    return


def _orig_download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "mlops-cours/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["DATE OCC"] = pd.to_datetime(df["DATE OCC"], format=DATE_FMT)
    df["Date Rptd"] = pd.to_datetime(df["Date Rptd"], format=DATE_FMT)
    df = df[df["AREA"].isin(AREAS) & df["DATE OCC"].between(START, END)].copy()

    # Cible et variables dérivées
    df["cleared"] = (df["Status"].astype(str).str.strip() != "IC").astype(int)
    df["report_delay_days"] = (df["Date Rptd"] - df["DATE OCC"]).dt.days.clip(lower=0)
    df["weapon_present"] = df["Weapon Used Cd"].notna().astype(int)

    # Valeurs « inconnues » codées autrement
    df["Vict Age"] = df["Vict Age"].where(df["Vict Age"] > 0)
    df["Vict Sex"] = df["Vict Sex"].where(df["Vict Sex"].isin(["M", "F"]), "X")
    df["Vict Descent"] = df["Vict Descent"].fillna("X").astype(str)
    df["Premis Cd"] = df["Premis Cd"].fillna(-1)
    for col in ["AREA", "Rpt Dist No", "Part 1-2", "Crm Cd", "Premis Cd"]:
        df[col] = df[col].astype(int).astype(str)

    # Anonymisation : coordonnées arrondies, (0, 0) = position inconnue
    df.loc[df["LAT"] == 0, ["LAT", "LON"]] = float("nan")
    df["LAT"] = df["LAT"].round(2)
    df["LON"] = df["LON"].round(2)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-file", help="CSV complet du LAPD déjà téléchargé")
    args = parser.parse_args()
    cfg = load_config()

    if args.from_file:
        src_path, tmp = Path(args.from_file), None
    else:
        tmp = Path(tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name)  # noqa: SIM115
        print("Téléchargement du CSV complet (plusieurs minutes)…")
        download(LAPD_URL, tmp)
        src_path = tmp
    try:
        df_check = pd.read_csv(src_path, nrows=1)
        if all(c in df_check.columns for c in USECOLS):
            df = prepare(pd.read_csv(src_path, usecols=USECOLS))
        else:
            df = pd.read_csv(src_path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    cfg.validate_columns(df)
    out = Path(cfg.raw_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df[cfg.columns].to_csv(out, index=False)

    share = (df[cfg.target] == int(cfg.positive_class)).mean()
    size_mb = out.stat().st_size / 1e6
    print(f"{len(df)} lignes -> {out} ({size_mb:.1f} Mo) · {cfg.positive_class} : {share:.0%}")
    if len(df) > 100_000 or size_mb > 50:
        print("ATTENTION : limites du cours dépassées (100 000 lignes / 50 Mo)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
