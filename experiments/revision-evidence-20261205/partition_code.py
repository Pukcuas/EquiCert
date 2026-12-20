"""Optimal fixed-length per-item side information about answer equality under a free shared key."""
import argparse
import csv
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from panels import csvout


@lru_cache(maxsize=None)
def completions(left, used, limit):
    if left == 0:
        return 1
    total = used * completions(left-1, used, limit)
    if used < limit:
        total += completions(left-1, used+1, limit)
    return total


def anonymous(answers):
    names = {}
    return tuple(names.setdefault(int(v), len(names)) for v in answers)


def encode(seq, limit):
    used, value = 0, 0
    for pos, symbol in enumerate(seq):
        assert 0 <= symbol <= used and symbol < limit
        value += symbol * completions(len(seq)-pos-1, used, limit)
        used += int(symbol == used)
    return value


def decode(code, length, limit):
    result = []
    used = 0
    for pos in range(length):
        sub = completions(length-pos-1, used, limit)
        if code < used*sub:
            symbol, code = divmod(code, sub)
        else:
            assert used < limit
            code -= used*sub
            symbol = used
            used += 1
        result.append(symbol)
    assert code == 0
    return tuple(result)


def exhaustive():
    total = 0
    for k in range(2,6):
        for w in range(7):
            states = {anonymous(x) for x in itertools.product(range(k-1),repeat=w)}
            count = completions(w,0,k-1)
            assert len(states) == count
            seen = set()
            for state in states:
                index = encode(state,k-1)
                assert decode(index,w,k-1) == state
                signature = tuple(state[a] == state[b] for a in range(w) for b in range(a))
                seen.add(signature)
            assert len(seen) == count
            assert sorted(encode(s,k-1) for s in states) == list(range(count))
            total += len(states)
    return total


def run(root):
    checks = exhaustive()
    folder = root/"codes"
    folder.mkdir(exist_ok=True)
    result=[]
    for file in sorted((root/"prepared").glob("*.npz")):
        d=dict(np.load(file));k=int(d["k"])
        if k==0:
            continue
        choices=d["choices"];old=d["old"];h=choices.shape[1]
        chunks=[];widths=[];named_bits=0;affected=0
        for past,x in zip(old,choices):
            wrong=x[past==0];seq=anonymous(wrong);w=len(wrong)
            count=completions(w,0,k-1)
            width=(count-1).bit_length()
            ix=encode(seq,k-1)
            if width:
                chunks.append(format(ix,f"0{width}b"))
            widths.append(width)
            named_bits+=((k-1)**w-1).bit_length()
            affected+=width>0
        bits="".join(chunks)
        padded=bits+"0"*((-len(bits))%8)
        target=folder/(file.stem+".bin")
        target.write_bytes(bytes(int(padded[p:p+8],2) for p in range(0,len(padded),8)))
        loaded="".join(f"{byte:08b}" for byte in target.read_bytes())
        position=0;pair_checks=0
        for q,past in enumerate(old):
            width=widths[q];w=int((past==0).sum())
            number=int(loaded[position:position+width],2) if width else 0
            position+=width
            # Decoder input is only old correctness and the archived bitstream.
            inferred=np.zeros(h,dtype="i2")
            inferred[past==0]=1+np.array(decode(number,w,k-1),dtype="i2")
            assert np.array_equal(inferred[:,None]==inferred[None,:],choices[q,:,None]==choices[q,None,:])
            pair_checks+=h*(h-1)//2
        assert position==len(bits)
        result.append(dict(board=file.stem,rows=len(old),systems=h,k=k,rows_needing_extra_bits=affected,
            equality_bits=len(bits),named_wrong_answer_bits=named_bits,packed_bytes=target.stat().st_size,
            decoded_pair_equalities=pair_checks))
    csvout(root/"results/partition-size.csv",result)
    (root/"results/partition-proof-check.json").write_text(json.dumps(dict(
        exhaustively_enumerated_partitions=checks,decoded_rows=sum(r["rows"] for r in result),
        decoded_pair_equalities=sum(r["decoded_pair_equalities"] for r in result)),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);run(p.parse_args().root)
