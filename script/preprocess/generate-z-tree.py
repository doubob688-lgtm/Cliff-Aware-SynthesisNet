"""Generate frozen 3-RXN tree embeddings for the single-step Doyle benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from cliffnet.baseline import load_predictor
from cliffnet.buchwald import RAW_FILE, load_and_audit
from cliffnet.encoder import FrozenTreeEncoder
from cliffnet.experiment import native_tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw-file", type=Path, default=RAW_FILE)
    parser.add_argument("--output", type=Path, default=Path("process/pathway"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    frame, audit = load_and_audit(args.raw_file)
    aryls = sorted(frame["Aryl halide"].unique())
    graphs = [native_tree(aryl, audit["products_by_aryl"][aryl]) for aryl in aryls]
    predictor, config = load_predictor(args.checkpoint)
    encoder = FrozenTreeEncoder(predictor)
    with torch.inference_mode():
        z_tree = encoder.encode_tree(Batch.from_data_list(graphs)).z_tree.cpu().numpy()
    if z_tree.shape != (len(aryls), 1200) or not np.isfinite(z_tree).all():
        raise ValueError("Invalid frozen tree embeddings")
    route_index = {record["reaction_id"]: aryls.index(record["Aryl halide"])
                   for _, record in frame.iterrows()}
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "z_tree.npy", z_tree)
    (args.output / "summary.json").write_text(json.dumps({
        "route_index": route_index,
        "aryl_order": aryls,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "raw_sha256": audit["raw_sha256"],
        "embedding_shape": list(z_tree.shape),
        "model_config": config,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Generated {args.output / 'z_tree.npy'} with shape {z_tree.shape}")


if __name__ == "__main__":
    main()
