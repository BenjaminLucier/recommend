"""Downloads a dataset and splits it into data/<name>/train.bin and test.bin.

Each file is (user, item) pairs of little-endian u32, oldest first.
"""

import gzip
import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str


SOURCES = {
    "ml-1m": Source(
        "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    ),
    "ml-20m": Source(
        "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
        "96f243c338a8665f6bcc89c53edf6ee39162a846940de6b7c8c48aeada765ff3",
    ),
    "gowalla": Source(
        "https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz",
        "c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0",
    ),
}


def download(source: Source) -> Path:
    """The downloaded file, fetched once and checked every time."""
    path = DATA / source.url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"downloading {source.url}")
        partial = path.with_name(path.name + ".partial")
        with urllib.request.urlopen(source.url) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        partial.rename(path)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != source.sha256:
        raise SystemExit(f"{path} has SHA-256 {digest}, expected {source.sha256}")
    return path


def movielens(name: str, path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Ratings of 4 and up count as a choice. Each user's last fifth is the test data.

    Most people rate everything in one sitting, so splitting everyone at one moment would leave
    few users with both a past and a future.
    """
    with zipfile.ZipFile(path) as archive:
        if name == "ml-1m":
            raw = archive.read("ml-1m/ratings.dat").replace(b"::", b",")
            rows = pl.read_csv(raw, has_header=False, new_columns=["user", "item", "rating", "at"])
        else:
            rows = pl.read_csv(archive.read("ml-20m/ratings.csv"))
            rows = rows.rename({"userId": "user", "movieId": "item", "timestamp": "at"})
    liked = rows.filter(pl.col("rating") >= 4).sort("at", maintain_order=True)
    rank = pl.int_range(pl.len()).over("user")
    in_test = rank >= (pl.len().over("user") * 0.8).ceil()
    liked = liked.with_columns(in_test=in_test)
    return liked.filter(~pl.col("in_test")), liked.filter("in_test")


def gowalla(path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Check-ins at places. The last tenth, by time, is the test data."""
    with gzip.open(path) as file:
        rows = pl.read_csv(
            file.read(),
            separator="\t",
            has_header=False,
            new_columns=["user", "at", "latitude", "longitude", "item"],
        )
    rows = rows.sort("at", maintain_order=True)  # ISO 8601, so text order is time order.
    n_train = len(rows) * 9 // 10
    return rows[:n_train], rows[n_train:]


def prepare(name: str) -> Path:
    """The folder with the dataset's split, made on first use."""
    folder = DATA / name
    if (folder / "test.bin").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    path = download(SOURCES[name])
    train, test = gowalla(path) if name == "gowalla" else movielens(name, path)
    # Number the ids from 0, so they can index matrices.
    both = pl.concat([train.select("user", "item"), test.select("user", "item")])
    pairs = np.column_stack(
        [np.unique(both[column].to_numpy(), return_inverse=True)[1] for column in both.columns]
    ).astype("<u4")
    pairs[: len(train)].tofile(folder / "train.bin")
    pairs[len(train) :].tofile(folder / "test.bin")
    return folder
