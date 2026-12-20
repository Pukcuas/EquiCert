"""Give the authors' unmodified selection scripts the old matrix and capture their returned sample."""
import argparse
from contextlib import chdir
import csv
import json
import math
import random
import runpy
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

import numpy as np
from run_published import HERE, Path, certificate_inputs, load_board, measure


def select(old, k, seed, method):
    scenario = "fixed_board"
    source = ModuleType("main")
    source.lb = {scenario: {"correctness": old}}
    source.done_count = old.shape[1]
    source.to_analyze = False
    test = ModuleType("test")
    captured = {}

    def capture(indices, weights):
        captured["ids"] = indices[scenario]
        assert all(weight == len(old)/k for weight in weights[scenario])
        return {}

    test.test_all = capture
    program = HERE / "sources/li_xiong" / f"{method}.py"
    # The release uses floor(n * rate). Choose an interior rate for exactly our paid k.
    argv = [str(program), str((k+0.25)/len(old)), "False"]
    original_seed = random.seed
    def registered_seed(value):
        assert value == 1452
        original_seed(seed)
    rng_state = random.getstate()
    try:
        with tempfile.TemporaryDirectory() as temp, chdir(temp), patch.dict(sys.modules, {"main": source, "test": test}), patch.object(sys, "argv", argv), patch.object(random, "seed", registered_seed):
            runpy.run_path(str(program), run_name="__main__")
    finally:
        random.setstate(rng_state)
    result = np.array(captured["ids"], dtype=int)
    assert len(result) == len(set(result)) == k and np.all((result>=0) & (result<len(old)))
    return result


def run(archive):
    rows = []
    for board in json.loads((HERE / "protocol.json").read_text())["retrieval_boards"]:
        old, new, groups, ids, _ = load_board(archive, board)
        cert = certificate_inputs(old, groups, board)
        for pct in (20,50,75,90):
            k = math.ceil(len(old)*pct/100)
            for seed in (0,1,2,1452):
                for method in ("bestsample","anneal"):
                    chosen = select(old, k, seed, method)
                    prediction = new[chosen].mean(0)
                    metrics = measure(old, new, cert, chosen, prediction)
                    rows.append(dict(board=board, method="li_xiong_"+method, budget=pct, seed=seed,
                                     n=len(old), systems=old.shape[1], paid=k, **metrics,
                                     native_l2=float(np.linalg.norm(prediction-new.mean(0))),
                                     order=" ".join(map(str, chosen)),
                                     query_ids=json.dumps(ids[chosen].tolist(), ensure_ascii=False)))
        print(board, len(rows), flush=True)
    with (HERE / "results/emnlp-queries.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    run(parser.parse_args().archive)

