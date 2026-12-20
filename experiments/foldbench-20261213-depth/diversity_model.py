"""CPU inference for the released multilingual MiniLM int8 variant, with archived WMT outputs only."""
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import re
import tarfile
from collections import defaultdict
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "foldbench-20261212-comparison" / "sources"
REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
FILES = [
  [
    "config.json",
    645,
    "c06d5b49495f044e6380e68a60538be17a6bd5d1"
  ],
  [
    "modules.json",
    229,
    "f7640f94e81bb7f4f04daf1668850b38763a13d9"
  ],
  [
    "sentence_bert_config.json",
    53,
    "5fd10429389515d3e5cccdeda08cae5fea1ae82e"
  ],
  [
    "tokenizer.json",
    9081518,
    "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"
  ],
  [
    "tokenizer_config.json",
    526,
    "3c1b565ae10a15a1d0c31096f834af2fd9359e91"
  ],
  [
    "1_Pooling/config.json",
    190,
    "d1514c3162bbe87b343f565fadc62e6c06f04f03"
  ],
  [
    "onnx/model_qint8_arm64.onnx",
    118412398,
    "783fea82d71a58179b830a4dbd2d58447e640609e98eedf9ffa12622d375a672"
  ]
]
BATCH = 32
THREADS = 3


def check_models():
    paths = {}
    for key, size, expected in FILES:
        path = HERE / ("diversity-" + key.replace("/", "-"))
        raw = path.read_bytes()
        assert len(raw) == size, key
        if len(expected) == 64:
            digest = hashlib.sha256(raw).hexdigest()
        else:
            digest = hashlib.sha1(f"blob {size}\0".encode() + raw).hexdigest()
        assert digest == expected, key
        paths[key] = path
    spec = json.loads(paths["sentence_bert_config.json"].read_bytes())
    assert spec == {"max_seq_length": 128, "do_lower_case": False}
    cfg = json.loads(paths["config.json"].read_bytes())
    assert cfg["hidden_size"] == 384 and cfg["num_hidden_layers"] == 12
    modules = json.loads(paths["modules.json"].read_bytes())
    assert [m["type"].split(".")[-1] for m in modules] == ["Transformer", "Pooling"]
    pool = json.loads(paths["1_Pooling/config.json"].read_bytes())
    assert [k for k,v in pool.items() if k.startswith("pooling_mode") and v] == ["pooling_mode_mean_tokens"]
    return paths


def clean_texts(board):
    meta = json.load(gzip.open(HERE / f"extras-{board}.meta.json.gz"))
    names, keys = meta["systems"], meta["keys"]
    path = SRC / ("mqm-" + board.split("-")[-1] + ".tar.gz")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["input_sha256"][str(path.relative_to(HERE.parent))]
    texts = defaultdict(set)
    with tarfile.open(path, "r:gz") as t:
        file, = [m for m in t if m.name.endswith(".tsv") and not Path(m.name).name.startswith("._")]
        data = t.extractfile(file)
        assert data.readline().decode().split("\t")[6] == "target"
        for row in data:
            fields = row.decode().rstrip("\n").split("\t")
            if len(fields) < 7 or fields[0] not in names or not fields[4]:
                continue
            text = " ".join(re.sub(r"</?v>", "", fields[6]).replace(chr(96), "'").split())
            texts[tuple(fields[1:4]),fields[0]].add(text)
    flat = []
    for key in keys:
        for m in names:
            x, = texts[tuple(key),m]
            assert "<v>" not in x and "</v>" not in x
            flat.append(x)
    return flat, keys, names


def encode(board, session, tok):
    start = time.monotonic()
    flat, keys, names = clean_texts(board)
    # Same output matrix order, per-board character-length sorting and default 32-item
    # batches as SentenceTransformer.encode. Quantization may depend on batch composition.
    order = np.argsort([-len(x) for x in flat])
    requested = [v.name for v in session.get_inputs()]
    result = np.empty((len(order),384), dtype=np.float32)
    lengths = []
    for start_at in range(0,len(order),BATCH):
        ix = order[start_at:start_at+BATCH]
        data = tok.encode_batch([flat[i] for i in ix])
        fields = dict(input_ids=[e.ids for e in data], attention_mask=[e.attention_mask for e in data],
                      token_type_ids=[e.type_ids for e in data])
        x = {k:np.asarray(fields[k],dtype=np.int64) for k in requested}
        hidden = session.run(None,x)[0]
        mask = np.asarray(fields["attention_mask"],dtype=np.float32)
        assert hidden.shape == mask.shape + (384,) and mask.shape[1] <= 128
        size = mask.sum(1,keepdims=True)
        lengths.extend(size[:,0].tolist())
        result[ix] = (hidden * mask[:,:,None]).sum(axis=1) / size
        if start_at % 3200 == 0:
            print(board,start_at,len(flat),round(time.monotonic()-start,2),flush=True)
    assert np.isfinite(result).all()
    emb = result.reshape(len(keys),len(names),384)
    # Preserve the author's pair order, dtype, unnormalized inner products and sign.
    u = np.array([-np.average([np.dot(a,b) for a,b in itertools.combinations(row,2)]) for row in emb])
    z = emb.astype(np.float64)
    ref = -(np.square(z.sum(1)).sum(1)-np.square(z).sum((1,2)))/(len(names)*(len(names)-1))
    assert np.allclose(u,ref,rtol=2e-6,atol=1e-5)
    info = dict(board=board,model=REPO,revision=REV,files=FILES,quantization="qint8_arm64",
                onnxruntime=ort.__version__,provider=session.get_providers(),inputs=requested,
                tokenizers=tokenizers.__version__,numpy=np.__version__,platform=platform.machine(),
                outputs=len(flat),at_length_limit=lengths.count(128.),batch=BATCH,threads=THREADS,
                max_length=max(lengths),min_length=min(lengths),mean_length=float(np.mean(lengths)),
                mean_l2_norm=float(np.linalg.norm(result,axis=1).mean()),
                pooling="attention-mask mean including special tokens, no normalization",
                embeddings_sha256=hashlib.sha256(result.tobytes()).hexdigest(),
                text_sha256=hashlib.sha256(json.dumps(flat,ensure_ascii=False).encode()).hexdigest(),
                max_algebra_error=float(np.max(abs(ref-u))), seconds=time.monotonic()-start)
    np.savez_compressed(HERE / f"diversity-{board}-features.npz", score=u,
                        systems=np.asarray(names),keys=np.asarray(keys),info=json.dumps(info))
    print(board,len(keys),len(names),round(info["seconds"],2),flush=True)


if __name__ == "__main__":
    paths = check_models()
    tok = Tokenizer.from_file(str(paths["tokenizer.json"]))
    assert tok.token_to_id("<pad>") == 1
    tok.enable_padding(pad_id=1,pad_token="<pad>")
    tok.enable_truncation(max_length=128)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(paths["onnx/model_qint8_arm64.onnx"]),opts,
                                   providers=["CPUExecutionProvider"])
    assert session.get_providers() == ["CPUExecutionProvider"]
    for b in ("wmt23-ende","wmt23-zhen"):
        encode(b, session, tok)
