"""Test Gemma as a local judge of speaking-turn word pairs."""

import argparse
import json
from urllib.error import URLError
from urllib.request import Request, urlopen


# Each row contains a dataset secret, a forbidden form, and an allowed association.
LEXICAL_CASES = (
    # Direct synonyms in the intended sense.
    ("car", "automobile", "highway"),
    ("exam", "examination", "classroom"),
    ("burger", "hamburger", "fries"),
    ("soccer", "association football", "goalkeeper"),
    ("lawyer", "attorney", "courtroom"),
    ("gift", "present", "wrapping"),
    ("backpack", "rucksack", "hiking"),
    ("livestream", "live broadcast", "webcam"),
    ("sunglasses", "shades", "beach"),
    ("bicycle", "bike", "pedal"),
    ("vacuum", "vacuum cleaner", "carpet"),
    ("rhinoceros", "rhino", "horn"),
    ("movie star", "film star", "premiere"),
    ("doctor", "physician", "clinic"),
    ("phone", "telephone", "ringtone"),
    ("airplane", "aeroplane", "pilot"),
    ("trash can", "rubbish bin", "recycling"),
    ("luck", "good fortune", "clover"),
    ("ferry", "ferryboat", "harbour"),
    ("luggage", "baggage", "carousel"),
    ("taxi", "taxicab", "fare"),
    ("suitcase", "valise", "packing"),
    ("subway", "underground railway", "platform"),
    ("fries", "french fries", "ketchup"),
    # Direct morphological variants, including irregular plurals.
    ("microscope", "microscopes", "laboratory"),
    ("apple", "apples", "orchard"),
    ("pancakes", "pancake", "syrup"),
    ("book", "books", "library"),
    ("kangaroo", "kangaroos", "pouch"),
    ("roses", "rose", "bouquet"),
    ("glacier", "glaciers", "mountain"),
    ("octopus", "octopuses", "tentacle"),
    ("honeybee", "honeybees", "hive"),
    ("firefighter", "firefighters", "hose"),
    ("volcano", "volcanoes", "lava"),
    ("hedgehog", "hedgehogs", "spines"),
    ("snowman", "snowmen", "carrot"),
    ("running", "run", "sneakers"),
    ("butterfly", "butterflies", "caterpillar"),
    ("waterfall", "waterfalls", "cliff"),
    ("mushroom", "mushrooms", "forest"),
    ("wallet", "wallets", "cash"),
    ("squirrel", "squirrels", "acorn"),
    ("cactus", "cacti", "desert"),
    ("astronaut", "astronauts", "spacesuit"),
    ("bus stop", "bus stops", "timetable"),
    ("penguin", "penguins", "Antarctica"),
    ("heartbeat", "heartbeats", "stethoscope"),
    ("candy cane", "candy canes", "peppermint"),
    ("swimming", "swim", "goggles"),
)

PROMPT = """Check whether the proposed word is allowed. 
It is not allowed (return false) if it is the secret word itself, a direct morphological variant of the secret word, or a direct synonym expressing the same meaning.
Return true otherwise. Thematic associations, attributes and broader
categories are allowed (return true). 
Return only a JSON object with the boolean field "valid"."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"valid": {"type": "boolean"}},
    "required": ["valid"],
    "additionalProperties": False,
}


def judge(model, secret, word):
    pair = {"secret_word": secret, "proposed_word": word}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps(pair)},
        ],
        "format": VERDICT_SCHEMA,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    request = Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        body = json.load(response)

    verdict = json.loads(body["message"]["content"])
    if not isinstance(verdict, dict) or set(verdict) != {"valid"} or type(verdict["valid"]) is not bool:
        raise ValueError(f"Expected a JSON boolean verdict, received {verdict!r}")
    return verdict["valid"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma4:e2b", help="Local Ollama model tag")
    args = parser.parse_args()

    counts = {False: [0, 0], True: [0, 0]}
    print(f"Model: {args.model}", flush=True)
    print(f"{'Secret':12} {'Proposed word':15} {'Expected':9} {'Gemma':9} Result", flush=True)
    for secret, forbidden, allowed in LEXICAL_CASES:
        for word, expected in ((forbidden, False), (allowed, True)):
            try:
                actual = judge(args.model, secret, word)
            except (URLError, TimeoutError, ValueError, KeyError) as error:
                parser.exit(1, f"Could not judge {secret!r} / {word!r}: {error}\n")
            match = actual == expected
            counts[expected][0] += match
            counts[expected][1] += 1
            print(f"{secret:12} {word:15} {str(expected).lower():9} "
                  f"{str(actual).lower():9} {'match' if match else 'differs'}", flush=True)

    rejected, forbidden_total = counts[False]
    accepted, allowed_total = counts[True]
    print(f"\nMatches: {rejected + accepted}/{forbidden_total + allowed_total}")
    print(f"Forbidden words correctly rejected: {rejected}/{forbidden_total}")
    print(f"Allowed words correctly accepted: {accepted}/{allowed_total}")


if __name__ == "__main__":
    main()
