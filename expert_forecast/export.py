"""Write a trained checkpoint as a SECCF2 file for the engine.

    python -m expert_forecast.export best.pt --profile expert-profile.bin --out forecaster.seccf2.bin
"""
import argparse
import hashlib

import numpy as np
import torch

from .history import rank_feature
from .modelfile import ModelFile, write_model
from .trace import read_ranking

# The engine refuses a file whose inputs mean something else than the ones it computes. It compares FEATURE_VERSION;
# the hash of this description is stored beside it as a reminder.
FEATURES = "expert_forecast/history.py, feature version 1"


def to_model_file(config, state, rank_log, w=0.0, theta_ms=0.05, miss_ms=0.107):
    order = ["E", "b", "U", "theta", "rank_log", "topic_hls"] + [f"mlp.{i}.{k}" for i in (0, 2, 4)
                                                                 for k in ("weight", "bias")]
    order += [f"film_c{i}.{k}" for i in (1, 2) for k in ("weight", "bias")]
    tensors = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state.items()}
    tensors["rank_log"] = np.asarray(rank_log, np.float32)
    tensors["topic_hls"] = np.asarray(config["topic_half_lives"], np.float32)
    return ModelFile(config["n_layers"], config["n_expert"], config["ctx_dim"], config["embed_dim"],
                     tuple(config["topic_half_lives"]), tuple(config["half_life_range"]),
                     dict(w=w, theta_ms=theta_ms, miss_ms=miss_ms), {k: tensors[k] for k in order},
                     hashlib.sha256(FEATURES.encode()).digest())


def main():
    ap = argparse.ArgumentParser(description="Write a trained checkpoint as a SECCF2 file for the engine.")
    ap.add_argument("checkpoint")
    ap.add_argument("--profile", required=True, help="the expert-profile.bin the forecaster was trained with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=float, default=0.0, help="weight of the far range R4 in an expert's value")
    ap.add_argument("--theta", type=float, default=0.05, help="smallest gain (ms) that justifies a swap")
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    c = ck["config"]
    ranking = read_ranking(a.profile, c["n_expert"])
    write_model(a.out, to_model_file(c, ck["state"], rank_feature(ranking, c["n_layers"] * c["n_expert"]),
                                     a.w, a.theta))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
