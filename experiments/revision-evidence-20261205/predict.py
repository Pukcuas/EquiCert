"""Generate fixed public NLI-system predictions. Only the UID and task input enter inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

TASKS = ("snli", "mnli_m", "alphanli")
LABELS = ("entailment", "neutral", "contradiction")


def check_file(path, entry):
    with path.open("rb") as f:
        raw = f.read()
    if len(raw) != entry["size"]:
        raise ValueError(f"incomplete model file {path}")
    if entry.get("lfs"):
        digest = hashlib.sha256(raw).hexdigest()
        expected = entry["lfs"].get("sha256") or entry["lfs"].get("oid")
    else:
        digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()
        expected = entry["blobId"]
    if digest != expected:
        raise ValueError(f"wrong digest for {path}")


def examples(root, task):
    rows = [json.loads(s) for s in (root / "sources" / f"chaosNLI_{task}.jsonl").read_text().splitlines()]
    ids, text = [], []
    for r in rows:
        ids.append(str(r["uid"]))
        e = r["example"]
        if task == "alphanli":
            for key in ("hyp1", "hyp2"):
                text.append((e["obs1"] + " " + e[key], e["obs2"]))
        else:
            text.append((e["premise"], e["hypothesis"]))
    assert len(ids) == len(set(ids))
    return np.asarray(ids), text


def predict(root, model, threads, batch):
    source = root / "sources/models"
    spec = json.loads((source / "manifest.json").read_text())[model]
    folder = source / model
    for name, entry in spec["files"].items():
        check_file(folder / Path(name).name, entry)
    config = json.loads((folder / "config.json").read_text())
    labels = [config["id2label"][str(i)].lower() for i in range(3)]
    if sorted(labels) != sorted(LABELS):
        raise ValueError(f"unverified label order {labels}")
    canon = [labels.index(label) for label in LABELS]
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    pad_id = config["pad_token_id"]
    tokenizer.enable_padding(pad_id=pad_id, pad_token=tokenizer.id_to_token(pad_id))
    tokenizer.enable_truncation(max_length=384)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    weights = next(k for k in spec["files"] if k.endswith(".onnx"))
    session = ort.InferenceSession(str(folder / Path(weights).name), opts, providers=["CPUExecutionProvider"])
    needed = [i.name for i in session.get_inputs()]
    output = root / "predictions" / model
    output.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        ids, pairs = examples(root, task)
        order = sorted(range(len(pairs)), key=lambda j: sum(len(x) for x in pairs[j]))
        logits = np.zeros((len(pairs), 3), dtype=np.float32)
        for start in range(0, len(order), batch):
            ix = order[start:start+batch]
            enc = tokenizer.encode_batch([pairs[i] for i in ix])
            inputs = {"input_ids": [v.ids for v in enc], "attention_mask": [v.attention_mask for v in enc],
                      "token_type_ids": [v.type_ids for v in enc]}
            x = {k: np.asarray(inputs[k], dtype=np.int64) for k in needed}
            scores = session.run(None, x)[0]
            assert scores.shape == (len(ix), 3) and np.isfinite(scores).all()
            logits[ix] = scores[:, canon]
        exp = np.exp(logits.astype(np.float64) - logits.max(1, keepdims=True))
        prob = exp / exp.sum(1, keepdims=True)
        if task == "alphanli":
            decisions = prob[:, 0].reshape(-1, 2).argmax(1)
        else:
            decisions = logits.argmax(1)
        np.savez_compressed(output / f"{task}.npz", ids=ids, logits=logits, decision=decisions.astype("i1"))
        print(model, task, len(ids), flush=True)
    (output / "inference.json").write_text(json.dumps(dict(checkpoint=spec["sha"], providers=session.get_providers(),
        runtime=ort.__version__, max_length=384, batch_size=batch, intra_op_threads=threads, labels=LABELS),
        indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("model")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()
    predict(args.root, args.model, args.threads, args.batch)
