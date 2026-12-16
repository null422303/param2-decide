"""Train the head, then calibrate it. Two stages, on two disjoint slices.

Stage 1 (head)   cross-entropy against teacher distributions, on the training
                 groups.
Stage 2 (calib)  temperature per (question x language) + Mondrian conformal
                 threshold, on held-out groups only (1706.04599, 2107.07511).
                 Sharing data between the two stages is the classic way to get a
                 beautifully calibrated model that is calibrated to nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bank import Bank, Target, read_jsonl
from calibrate import Conformal, ece, fit_temperature
from embedder import EmbedderConfig, make_embedder
from field import FieldPooler
from head import TrainCfg, train
from predict import predict_all


def build_embedder(kind: str, cfg_path: str | None, states_path: Path, dim: int | None):
    if kind == "mock":
        alias = {}
        ap = states_path.parent / "alias.json"
        if ap.exists():
            alias = json.loads(ap.read_text(encoding="utf-8"))
        return make_embedder("mock", dim=dim or 256, alias_map=alias)
    cfg = EmbedderConfig.from_toml(cfg_path) if cfg_path else EmbedderConfig()
    if dim:
        cfg.dim = dim
    return make_embedder("http", cfg=cfg, cache_dir="cache")


def split_groups(states: list[dict], calib_every: int = 3) -> tuple[list[dict], list[dict]]:
    groups = sorted({s.get("group", s["id"]) for s in states})
    calib_groups = {g for i, g in enumerate(groups) if i % calib_every == 0}
    calib = [s for s in states if s.get("group", s["id"]) in calib_groups]
    fit = [s for s in states if s.get("group", s["id"]) not in calib_groups]
    return fit, calib


def fit_calibration(model, rows: list[dict], targets: dict[tuple[str, str], list[float]], alpha: float = 0.05):
    """Temperature + conformal, per (qid, lang), with fallbacks."""
    buckets: dict[str, list[tuple[np.ndarray, int]]] = {}
    for r in rows:
        t = targets.get((r["state_id"], r["qid"]))
        if t is None:
            continue
        p = np.asarray(r["probs"], dtype=np.float64)
        if len(p) != len(t):
            continue
        g = f"{r['qid']}|{r['lang']}"
        buckets.setdefault(g, []).append((p, int(np.argmax(t))))

    temperature: dict[str, float] = {}
    g_conf: list[float] = []
    g_ok: list[float] = []
    groups: list[str] = []
    for g, items in buckets.items():
        P = np.stack([p for p, _ in items])
        y = np.array([c for _, c in items])
        if len(items) >= 20:
            temperature[g] = fit_temperature(P, y)
        conf = P.max(axis=1)
        ok = (P.argmax(axis=1) == y).astype(float)
        groups += [g] * len(items)
        g_conf += conf.tolist()
        g_ok += ok.tolist()

    # coarse fallbacks for questions/languages with no direct fit
    by_type: dict[str, list[tuple[np.ndarray, int]]] = {}
    for r in rows:
        t = targets.get((r["state_id"], r["qid"]))
        if t is None:
            continue
        p = np.asarray(r["probs"], dtype=np.float64)
        by_type.setdefault(f"{r['type']}|{r['lang']}", []).append((p, int(np.argmax(t))))
    for g, items in by_type.items():
        if len(items) >= 20:
            temperature[g] = fit_temperature(np.stack([p for p, _ in items]), np.array([c for _, c in items]))
    if not temperature:
        P = np.stack([np.asarray(r["probs"]) for r in rows])
        rows_t = [targets.get((r["state_id"], r["qid"])) for r in rows]
        y = np.array([int(np.argmax(t)) for t in rows_t if t is not None])
        if len(y) == len(P):
            temperature["global"] = fit_temperature(P, y)

    conf_obj = Conformal(alpha=alpha)
    if groups:
        conf_obj.fit(groups, np.array(g_conf), np.array(g_ok))
    model.temperature = temperature
    model.tau = conf_obj.tau or {}

    # ECE before/after, per calibration bucket (option counts differ by type,
    # so this can never be one pooled number)
    ece_before, ece_after = {}, {}
    for g, items in buckets.items():
        P = np.stack([p for p, _ in items])
        y = np.array([c for _, c in items])
        ece_before[g] = ece(P, y)
        T = temperature.get(g, temperature.get("global", 1.0))
        Pt = np.stack([np.exp(np.log(np.clip(p, 1e-12, None)) / max(T, 1e-3)) for p in P])
        Pt = Pt / Pt.sum(axis=1, keepdims=True)
        ece_after[g] = ece(Pt, y)
    return model, conf_obj, {
        "n_calib": len(groups),
        "ece_before_by_group": ece_before,
        "ece_after_by_group": ece_after,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="runs/mock/targets.jsonl")
    ap.add_argument("--states", default=None)
    ap.add_argument("--bank", default="runs/mock/bank.json")
    ap.add_argument("--out", default="runs/mock/model")
    ap.add_argument("--embedder", choices=["mock", "http"], default="mock")
    ap.add_argument("--config", default=None, help="TOML with [embedder] for --embedder http")
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--calib-every", type=int, default=3)
    ap.add_argument("--instr-cond", action="store_true")
    args = ap.parse_args()

    targets_path = Path(args.targets)
    states_path = Path(args.states or targets_path.parent / "states.jsonl")
    bank = Bank.load(args.bank)
    states = read_jsonl(states_path)
    targets = [Target.from_json(d) for d in read_jsonl(targets_path)]
    target_map = {(t.state_id, t.qid): t.normalised() for t in targets}

    fit_states, calib_states = split_groups(states, args.calib_every)
    fit_ids = {s["id"] for s in fit_states}
    train_targets_path = targets_path.parent / "targets.fit.jsonl"
    from bank import write_jsonl

    write_jsonl(train_targets_path, [t.to_json() for t in targets if t.state_id in fit_ids])

    embedder = build_embedder(args.embedder, args.config, states_path, args.dim)
    pooler = FieldPooler(embedder)
    if hasattr(embedder, "fit_hubness"):
        embedder.fit_hubness([s["text"] for s in states])
        print(f"hubness fitted on {len(states)} states (mode={getattr(embedder, 'cfg').hubness})")
    print(f"embedder={getattr(embedder, 'tag', '?')} dim={embedder.dim} pooler chunks<= {pooler.max_chunks}")

    cfg = TrainCfg(epochs=args.epochs, lr=args.lr, instruction_conditioned=args.instr_cond)
    model = train(train_targets_path, bank, embedder, pooler, cfg, states_path=states_path)

    rows = predict_all(model, calib_states, bank, embedder, pooler, instr_cond=args.instr_cond)
    model, conf_obj, info = fit_calibration(model, rows, target_map, alpha=args.alpha)
    model.meta.update({"calibration": info, "alpha": args.alpha, "embedder": getattr(embedder, "tag", "?")})

    model.save(args.out)
    (Path(args.out) / "conformal.json").write_text(
        json.dumps({"alpha": args.alpha, "tau": conf_obj.tau, "coverage": conf_obj.coverage(
            [f"{r['qid']}|{r['lang']}" for r in rows],
            np.array([r["confidence"] for r in rows]) if rows else np.zeros(0),
            np.array([float(np.argmax(target_map[(r["state_id"], r["qid"])]) == int(np.argmax(r["probs"]))) if (r["state_id"], r["qid"]) in target_map else 0.0 for r in rows]) if rows else np.zeros(0),
        )}, indent=2),
        encoding="utf-8",
    )
    print(f"saved -> {args.out}")
    print(f"temperatures: {len(model.temperature)}  conformal groups: {len(model.tau)}")
    for k, v in sorted(model.temperature.items())[:8]:
        print(f"  T[{k}] = {v:.3f}")


if __name__ == "__main__":
    main()
