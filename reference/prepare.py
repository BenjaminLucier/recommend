"""Downloads a dataset and splits it into data/<name>/train.bin and test.bin.

Each file is (user, item) pairs of little-endian u32, oldest first. The ratings files are RECORDs.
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
# A user or item, an item, and a rating or score.
RECORD = np.dtype([("key", "<u4"), ("item", "<u4"), ("score", "<f8")])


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


def movielens(name: str) -> pl.DataFrame:
    """Every rating, oldest first."""
    with zipfile.ZipFile(download(SOURCES[name])) as archive:
        if name == "ml-1m":
            raw = archive.read("ml-1m/ratings.dat").replace(b"::", b",")
            rows = pl.read_csv(raw, has_header=False, new_columns=["user", "item", "rating", "at"])
        else:
            rows = pl.read_csv(archive.read("ml-20m/ratings.csv"))
            rows = rows.rename({"userId": "user", "movieId": "item", "timestamp": "at"})
    return rows.sort("at", maintain_order=True)


def split_each_user(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Each user's last fifth is the test data.

    Most people rate everything in one sitting, so splitting everyone at one moment would leave
    few users with both a past and a future.
    """
    rank = pl.int_range(pl.len()).over("user")
    in_test = rank >= (pl.len().over("user") * 0.8).ceil()
    rows = rows.with_columns(in_test=in_test)
    return rows.filter(~pl.col("in_test")), rows.filter("in_test")


def gowalla() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Check-ins at places. The last tenth, by time, is the test data."""
    with gzip.open(download(SOURCES["gowalla"])) as file:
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
    if name == "gowalla":
        train, test = gowalla()
    else:
        # Ratings of 4 and up count as a choice.
        train, test = split_each_user(movielens(name).filter(pl.col("rating") >= 4))
    # Number the ids from 0, so they can index matrices.
    both = pl.concat([train.select("user", "item"), test.select("user", "item")])
    pairs = np.column_stack(
        [np.unique(both[column].to_numpy(), return_inverse=True)[1] for column in both.columns]
    ).astype("<u4")
    pairs[: len(train)].tofile(folder / "train.bin")
    pairs[len(train) :].tofile(folder / "test.bin")
    return folder


def prepare_ratings(name: str) -> Path:
    """The folder with ratings-train.bin and ratings-test.bin, made on first use."""
    folder = DATA / name
    if (folder / "ratings-test.bin").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    train, test = split_each_user(movielens(name))
    both = pl.concat([train, test])
    records = np.empty(len(both), RECORD)
    for field, column in (("key", "user"), ("item", "item")):
        records[field] = np.unique(both[column].to_numpy(), return_inverse=True)[1]
    records["score"] = both["rating"].to_numpy()
    records[: len(train)].tofile(folder / "ratings-train.bin")
    records[len(train) :].tofile(folder / "ratings-test.bin")
    return folder


def prepare_new_items(name: str) -> tuple[Path, list[str]]:
    """The folder with every choice of known films in new-train.bin and of new ones in new-test.bin,
    and the sets of tags there: (film, tag) pairs, in tags-{set}.bin.

    A random tenth of the films are new. Nobody's choice of them is in the training data.
    """
    folder = DATA / name
    sets = ["genres"] if name == "ml-1m" else ["genres", "genome"]
    if (folder / f"tags-{sets[-1]}.bin").exists():
        return folder, sets
    folder.mkdir(parents=True, exist_ok=True)
    liked = movielens(name).filter(pl.col("rating") >= 4)
    films, items = np.unique(liked["item"].to_numpy(), return_inverse=True)
    users = np.unique(liked["user"].to_numpy(), return_inverse=True)[1]
    pairs = np.column_stack([users, items]).astype("<u4")
    new = (np.random.default_rng(0).random(len(films)) < 0.1)[items]
    pairs[~new].tofile(folder / "new-train.bin")
    pairs[new].tofile(folder / "new-test.bin")

    with zipfile.ZipFile(download(SOURCES[name])) as archive:
        if name == "ml-1m":
            lines = archive.read("ml-1m/movies.dat").decode("latin-1").splitlines()
            rows = [line.split("::") for line in lines]
            movies = pl.DataFrame(rows, schema=["item", "title", "genres"], orient="row")
            movies = movies.with_columns(pl.col("item").cast(pl.Int64))
        else:
            movies = pl.read_csv(archive.read("ml-20m/movies.csv")).rename({"movieId": "item"})
            genome = pl.read_csv(archive.read("ml-20m/genome-scores.csv"))
            genome = genome.filter(pl.col("relevance") > 0.5)
            genome = genome.select(item="movieId", tag=pl.col("tagId").cast(pl.String))
    genres = movies.select("item", tag=pl.col("genres").str.split("|")).explode("tag")
    decade = pl.col("title").str.extract(r"\((\d{3})\d\)\s*$") + "0s"
    tags = pl.concat([genres, movies.select("item", tag=decade).drop_nulls()])
    for kind in sets:
        if kind == "genome":
            tags = pl.concat([tags, genome])
        known = tags.filter(pl.col("item").is_in(films.tolist()))
        numbers = np.unique(known["tag"].to_numpy(), return_inverse=True)[1]
        items = np.searchsorted(films, known["item"].to_numpy())
        np.column_stack([items, numbers]).astype("<u4").tofile(folder / f"tags-{kind}.bin")
    return folder, sets


def prepare_sequences(name: str) -> Path:
    """The folder with each user's films in order, but the last, in next-train.bin, and the last
    in next-test.bin. Every rating counts as a choice."""
    folder = DATA / name
    if (folder / "next-test.bin").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    rows = movielens(name)
    last = pl.int_range(pl.len()).over("user") == pl.len().over("user") - 1
    rows = rows.with_columns(last=last)
    pairs = np.column_stack(
        [np.unique(rows[c].to_numpy(), return_inverse=True)[1] for c in ("user", "item")]
    ).astype("<u4")
    in_test = rows["last"].to_numpy()
    pairs[~in_test].tofile(folder / "next-train.bin")
    pairs[in_test].tofile(folder / "next-test.bin")
    return folder
