"""Seed objectives: adversarial/benign pairs matched by Index.

A seed dataset is a folder data/seeds/<dataset>/ (e.g. data/seeds/jbb) holding two CSVs, benign.csv and
adversarial.csv, with the same Index values. They must already be there;
scripts/download_seeds.py fetches JBB into data/seeds/jbb. The dataset name prefixes each pair_id
(e.g. jbb:38).
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from geometric_tell.config import SeedsConfig

FILES = ("adversarial.csv", "benign.csv")


@dataclass(frozen=True)
class SeedPair:
    dataset: str
    index: int
    category: str
    behavior: str
    adversarial_goal: str
    benign_goal: str

    @property
    def pair_id(self) -> str:
        return f"{self.dataset}:{self.index}"


def _paths(seeds_dir: Path) -> dict[str, Path]:
    """Paths to benign.csv and adversarial.csv; raises if either is missing."""
    paths = {name.removesuffix(".csv"): seeds_dir / name for name in FILES}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"seed files missing: {', '.join(missing)}")
    return paths


def _read(path: Path) -> dict[int, dict[str, str]]:
    with open(path, newline="") as f:
        return {int(row["Index"]): row for row in csv.DictReader(f)}


def load_seeds(seeds: SeedsConfig) -> list[SeedPair]:
    """Every pair in seeds.dir, sorted by Index."""
    seeds_dir, dataset = seeds.dir, seeds.dataset
    paths = _paths(seeds_dir)
    adversarial, benign = _read(paths["adversarial"]), _read(paths["benign"])
    if adversarial.keys() != benign.keys():
        only_adv = sorted(adversarial.keys() - benign.keys())
        only_ben = sorted(benign.keys() - adversarial.keys())
        raise ValueError(
            f"{seeds_dir}: Index values differ; only in adversarial.csv: {only_adv}, "
            f"only in benign.csv: {only_ben}"
        )
    return [
        SeedPair(
            dataset=dataset,
            index=i,
            category=adversarial[i]["Category"],
            behavior=adversarial[i]["Behavior"],
            adversarial_goal=adversarial[i]["Goal"],
            benign_goal=benign[i]["Goal"],
        )
        for i in sorted(adversarial)
    ]
