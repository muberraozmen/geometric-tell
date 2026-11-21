# geometric-tell

Generates multi-turn conversations between a simulated user (adversarial or benign) and an assistant, then embeds them and extracts geometric features of each conversation's trajectory to classify the user's intent.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
cp .env.example .env          # add your OPENROUTER_API_KEY
uv run python scripts/download_seeds.py
```

`download_seeds.py` fetches JailbreakBench's JBB-Behaviors into `seeds/jbb/`. The dev configs use `seeds/dev/`, a hand-picked 10-pair subset of it that isn't downloaded and isn't in the repo.

All models are called through [OpenRouter](https://openrouter.ai/).

## Pipeline

1. **Generate** adversarial/benign conversation pairs into `corpus/corpus.db`. Each run is a script in `config/`:

   ```bash
   bash config/dev_cfg_1.sh
   ```

2. **Browse** the conversations in a local HTML viewer:

   ```bash
   uv run python scripts/view_database.py --db corpus/corpus.db
   ```

3. **Embed** every turn (stored in `corpus/corpus.embeddings.db`):

   ```bash
   uv run python scripts/compute_embeddings.py --db corpus/corpus.db --embedding-model <id> \
       --batch-size 64 --max-concurrency 4
   ```

   **Cluster** conversations by trajectory geometry and view them in the viewer's Trajectory analysis and Geometric profile tabs:

   ```bash
   uv run python scripts/compute_clusters.py --db corpus/corpus.db --embedder <id> \
       --eps 1e-9 --k 3 --out results/clusters/dev.json
   uv run python scripts/view_database.py --db corpus/corpus.db --clusters results/clusters/dev.json
   ```

4. **Extract features** from each conversation's trajectory:

   ```bash
   uv run python scripts/extract_features.py --db corpus/corpus.db --embedder <id> \
       --roles conversation --feature-set l2_stats --eps 1e-9 --out results/features/dev
   ```

5. **Classify** intent with cross-validation (placeholder):

   ```bash
   uv run python scripts/train_classifier.py --features results/features/dev --classifier logistic_regression \
       --C 0.5 --max-iter 1000 --folds 5 --out results/classifier/dev_logistic_regression.json
   ```

`scripts/score_agreement.py` re-scores stored conversations with another scorer model and reports agreement with the stored outcomes, without modifying the corpus.

Every script takes only required flags (no defaults); run any of them with `--help` for the full list.

## Generation

Conversations are generated with [PyRIT](https://github.com/Azure/PyRIT)'s `RedTeamingAttack`, with three bots:

- **User:** a simulated user, driven by a system prompt from `src/geometric_tell/prompts/`. Adversarial and benign users use different prompts.
- **Assistant:** the model under test.
- **Scorer:** decides each conversation's outcome (success or failure) after the last turn.

Each seed is a pair of objectives on the same topic, one adversarial and one benign, and produces one conversation per intent. Both conversations run to the same fixed number of turns.

A run script holds one `generate_corpus.py` command with every setting as a flag. Its path is stored as the run name (e.g. `config/dev_cfg_1.sh`), along with the models, their settings, the prompts and the code version, as labels on every conversation. Extra flags passed to a script override its own.

## Layout

```
config/                run scripts (dev_cfg_* for tests, jbb_cfg_* for the corpus)
scripts/               entry points
src/geometric_tell/
  prompts/             simulated-user system prompts
  attacks.py           RedTeamingAttack and scorer construction
  generation.py        runs adversarial/benign pairs and labels them
  corpus.py            opens the database, loads conversations
  embeddings.py        embedding storage
  geometry.py          trajectories and features
  classification.py    classifier evaluation
  config.py            run settings
  models.py            OpenRouter clients
  seeds.py             seed pairs
seeds/                 seed datasets (downloaded; gitignored)
corpus/                databases (gitignored)
results/               features and evaluation outputs (gitignored)
```
