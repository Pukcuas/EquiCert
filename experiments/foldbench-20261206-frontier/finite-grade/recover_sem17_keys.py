"""Recover original English topic spelling after proving a one-to-one key alignment."""
import json
from pathlib import Path
import zipfile

import numpy as np

from prepare_judge import BASE, save
from prepare_sentiment import parse


def folded(key):
    ident, topic = key.split("|", 1)
    return (ident, topic.casefold())


def main():
    src = json.loads((BASE / "sources/sem17-en-roster.json").read_text())
    with zipfile.ZipFile(BASE / "sources" / src["source_zip"]) as archive:
        assert archive.testzip() is None
        gold, conflict, invalid, short = parse(archive.read(src["gold_file"]))
        assert not conflict and not invalid and not short
        place = {folded(key): key for key in gold}
        assert len(place) == len(gold) == 12379
        keys = sorted(gold)
        mapped = []
        renamed = {}
        for filename in sorted(src["submitted_teams"]):
            raw, conflicts, _, short = parse(archive.read(filename))
            remap = {place[folded(k)]: v for k, v in raw.items()}
            assert not conflicts and not short and len(raw) == len(remap) == len(keys)
            assert remap.keys() == gold.keys()
            renamed[filename] = sum(k != place[folded(k)] for k in raw)
            mapped.append(remap)
    assert sum(renamed.values()) == 2979
    predictions = np.array([[model[k] for model in mapped] for k in keys], dtype="i1")
    reference = np.array([gold[k] for k in keys], dtype="i1")
    with np.load(BASE / "data/sem17-en.npz") as original:
        name = original["names"].tolist()
        fam = original["families"].tolist()
        indices = {k: i for i, k in enumerate(keys)}
        strict = [indices[k] for k in original["ids"]]
        assert np.array_equal(predictions[strict], original["pred"])
        assert np.array_equal(reference[strict], original["truth"])
        assert len(strict) == 9400
    meta = dict(src, join_normalization="same-tweet-casefold-topic", relabeled_keys=renamed,
                strict_original_rows=len(strict), new_rows=len(keys) - len(strict))
    save("sem17-en-aligned", keys, name, fam, reference, predictions, [-2,-1,0,1,2],
         [-1,-1,0,1,1], meta)
    print("Full English panel", len(keys), "teams", len(name), "strict rows reproduced", len(strict))


if __name__ == "__main__":
    main()
