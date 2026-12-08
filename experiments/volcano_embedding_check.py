"""Check word similarity and secret-word ranking."""

import argparse
import csv
from pathlib import Path
from time import perf_counter


PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "data" / "processed" / "secret_words_generator.csv"
MODEL = "Qwen/Qwen3-Embedding-4B"
FASTTEXT_MODEL = "fastText/cc.en.300"
FASTTEXT_PATH = PROJECT / "data" / "raw" / "cc.en.300.bin"
CASES = {
    "apple": (
        {"orchard": "associated", "cider": "associated", "core": "associated",
         "fruit": "generic", "pear": "nearby control", "microscope": "unrelated control"},
        ("fruit", "orchard", "cider"), "microscope",
    ),
    "firefighter": (
        {"siren": "associated", "hose": "associated", "ladder": "associated",
         "rescue": "generic", "soldier": "nearby control", "vanilla": "unrelated control"},
        ("rescue", "hose", "siren"), "vanilla",
    ),
    "ice cream": (
        {"sundae": "associated", "scoop": "associated", "freezer": "associated",
         "dessert": "generic", "glacier": "nearby control", "keyboard": "unrelated control"},
        ("dessert", "scoop", "freezer"), "keyboard",
    ),
    "patience": (
        {"waiting": "associated", "perseverance": "associated", "restraint": "associated",
         "virtue": "generic", "boredom": "nearby control", "toaster": "unrelated control"},
        ("virtue", "waiting", "restraint"), "toaster",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--all-cases", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    run_checks(args.model, args.batch_size, None if args.all_cases else ("apple",))


def load_embeddings(words, model_id, batch_size, *, compose_fasttext=False):
    import numpy as np

    cache_dir = PROJECT / "data" / "processed" / ".embedding_cache"
    encoding = "component-mean" if compose_fasttext else "plain-normalized"
    cache_path = cache_dir / f"{model_id.replace('/', '--')}--{encoding}.npz"
    embeddings = {}
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            embeddings.update(zip(cache["words"].tolist(), cache["vectors"]))

    missing = [word for word in words if word not in embeddings]
    if missing:
        start = perf_counter()
        if compose_fasttext:
            parts = list(dict.fromkeys(part for word in missing for part in word.split()))
            part_vectors = load_embeddings(parts, model_id, batch_size)
            vectors = [np.mean([part_vectors[part] for part in word.split()], axis=0)
                       for word in missing]
        elif model_id == FASTTEXT_MODEL:
            if not FASTTEXT_PATH.is_file():
                raise FileNotFoundError(f"Extract cc.en.300.bin.gz to {FASTTEXT_PATH}")
            import fasttext

            model = fasttext.load_model(str(FASTTEXT_PATH))
            start = perf_counter()
            vectors = [model.get_word_vector(word) for word in missing]
        else:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_id)
            start = perf_counter()
            vectors = model.encode(
                missing, prompt="", normalize_embeddings=True, batch_size=batch_size,
                show_progress_bar=True,
            )
        embeddings.update(zip(missing, vectors))
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary_path, words=list(embeddings), vectors=list(embeddings.values()))
        temporary_path.replace(cache_path)
        print(f"{model_id}: {len(missing)} new words encoded in {perf_counter() - start:.1f} s")
    print(f"Reused {len(words) - len(missing)} of {len(words)} vectors from {cache_path.name}")
    # Re-normalise after encoding to remove rounding from lower-precision inference.
    for word in words:
        vector = np.asarray(embeddings[word], dtype=np.float64)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"{model_id} returned an invalid embedding for {word!r}")
        embeddings[word] = vector / norm
    return embeddings


def run_checks(model_id=MODEL, batch_size=8, secrets=None):
    secrets = tuple(CASES if secrets is None else secrets)
    with DATASET.open(encoding="utf-8-sig", newline="") as source:
        dataset_words = list(dict.fromkeys(row["word"].lower() for row in csv.DictReader(source)))
    missing_secrets = set(secrets).difference(dataset_words)
    if missing_secrets:
        raise ValueError(f"Test secrets missing from generator dataset: {sorted(missing_secrets)}")

    words = list(dict.fromkeys([*dataset_words, *(
        word for secret in secrets for word in CASES[secret][0]
    )]))
    if model_id == FASTTEXT_MODEL and any(" " in word for word in words):
        compounds = [word for word in words if " " in word]
        parts = list(dict.fromkeys(part for word in words for part in word.split()))
        embeddings = load_embeddings(parts, model_id, batch_size)
        embeddings.update(load_embeddings(compounds, model_id, batch_size, compose_fasttext=True))
    else:
        embeddings = load_embeddings(words, model_id, batch_size)
    return {
        secret: inspect_case(secret, dataset_words, embeddings, CASES[secret])
        for secret in secrets
    }


def inspect_case(secret, candidates, embeddings, case):
    test_words, (first, second, third), control_word = case
    print(f"\n=== {secret} | {len(candidates)} ranking candidates ===")
    secret_vector = embeddings[secret]
    similarities = {word: float(secret_vector @ embeddings[word]) for word in test_words}
    labels = {
        "associated": "expected to fit",
        "generic": "broadly related",
        "nearby control": "similar topic",
        "unrelated control": "unrelated",
    }
    print("\nWord             Relation to secret     Cosine")
    for word in sorted(similarities, key=similarities.get, reverse=True):
        print(f"{word:16} {labels[test_words[word]]:22} {similarities[word]:.4f}")

    associated = [word for word, relation in test_words.items() if relation == "associated"]
    control_counts = {}
    for control in (word for word in test_words if test_words[word].endswith("control")):
        wins = sum(similarities[word] > similarities[control] for word in associated)
        control_counts[test_words[control]] = (wins, len(associated))
        print(f"Words expected to fit that scored higher than '{control}': {wins}/{len(associated)}")

    print("\nWords available | Secret rank | Secret score | Top five candidates")
    history_results = {}
    for history in [
        (first,),
        (first, second),
        (first, control_word),
        (first, second, third),
        (first, control_word, third),
    ]:
        history_mean = sum(embeddings[word] for word in history) / len(history)
        scores = {word: float(embeddings[word] @ history_mean) for word in candidates}
        secret_score = scores[secret]
        ahead = sum(score > secret_score for score in scores.values())
        tied = sum(score == secret_score for score in scores.values())
        rank = 1 + ahead + (tied - 1) / 2
        history_results[history] = (rank, secret_score)
        top = sorted(scores, key=scores.get, reverse=True)[:5]
        leaders = ", ".join(f"{word} ({scores[word]:.4f})" for word in top)
        print(f"{', '.join(history)} | {rank:g}/{len(candidates)} | {secret_score:.4f} | {leaders}")
    return control_counts, history_results


if __name__ == "__main__":
    main()
