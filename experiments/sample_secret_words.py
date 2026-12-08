"""Sample the secret-word dataset from the downloaded generator packs."""

import csv
import random
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PACK_DIR = PROJECT / "data" / "raw" / "secret_word_generator"
OUTPUT = PROJECT / "data" / "processed" / "secret_words_generator.csv"
SAMPLE_SIZE = 450
SEED = 42


def main():
    entries = {}
    for path in sorted(PACK_DIR.glob("*.txt")):
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        if len(lines) < 3 or not lines[0].strip() or lines[1].strip():
            raise ValueError(f"{path.name}: expected a category title followed by a blank line")
        category = lines[0].strip()

        for line in lines[2:]:
            word = " ".join(line.split())
            if word:
                # Keep the first spelling and collect categories across all packs.
                _, categories = entries.setdefault(word.casefold(), (word, set()))
                categories.add(category)

    if len(entries) < SAMPLE_SIZE:
        raise ValueError(f"Found {len(entries)} unique words, but need {SAMPLE_SIZE}")

    sample = random.Random(SEED).sample(sorted(entries), SAMPLE_SIZE)
    with OUTPUT.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["word", "category"])
        for key in sample:
            word, categories = entries[key]
            writer.writerow([word, " | ".join(sorted(categories))])

    print(f"Wrote {len(sample)} of {len(entries)} unique words to {OUTPUT} (seed {SEED}).")


if __name__ == "__main__":
    main()
