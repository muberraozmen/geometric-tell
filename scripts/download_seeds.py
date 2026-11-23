"""Download seed datasets into data/seeds/<name>/ as benign.csv and adversarial.csv.

JBB-Behaviors is pinned to a revision and fetched through the Hugging Face cache in
data/seeds/jbb/.cache (gitignored). Files already present are left as they are.

    uv run python scripts/download_seeds.py
"""

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

JBB_DATASET = "JailbreakBench/JBB-Behaviors"
JBB_REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"
# local filename -> filename in the HF dataset repo
JBB_FILES = {"adversarial.csv": "data/harmful-behaviors.csv", "benign.csv": "data/benign-behaviors.csv"}


def download_jbb(seeds_dir: Path = Path("data/seeds/jbb")) -> None:
    seeds_dir.mkdir(parents=True, exist_ok=True)
    for local_name, repo_filename in JBB_FILES.items():
        path = seeds_dir / local_name
        if path.exists():
            print(f"exists: {path}")
            continue
        cached = hf_hub_download(
            repo_id=JBB_DATASET,
            filename=repo_filename,
            repo_type="dataset",
            revision=JBB_REVISION,
            cache_dir=seeds_dir / ".cache",
        )
        shutil.copyfile(cached, path)
        print(f"downloaded: {path}")


if __name__ == "__main__":
    download_jbb()
