"""Run FedBank over one hospital stream at one label budget.

    python train.py --config configs/iamata25.yaml --budget 10 --seed 1 --data-root data --output runs/iamata25_b10_seed1

The hospitals join one at a time in the stream's order. Each one reads the experts published before it, trains its
own model and publishes its expert (fedbank.hospital.join). Outputs in --output:

    results.jsonl     one record per hospital (test accuracy, balanced accuracy and AUROC before training and after
                      the evaluation epochs, training losses, peers read and their learned weights, publish summary)
    summary.json      mean over the hospitals of the final test metrics
    bank/<name>.pt    the published experts (the append-only bank)
    heads/<name>.pt   the hospitals' heads (local, never published; with bank/ they rebuild every hospital's model)
    config.json, train.log

An interrupted run resumes after the last hospital whose record and expert were written.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from fedbank.bank import ExpertBank
from fedbank.config import Config
from fedbank.data import Stream
from fedbank.hospital import join
from fedbank.utils import save_json, seed_everything, setup_logging
from fedbank.vit import build_backbone

ROOT = Path(__file__).resolve().parent


def summarise(records):
    final = {}
    for key in ("balanced_accuracy", "auroc", "accuracy"):
        values = [r["curves"][key][str(max(map(int, r["curves"][key])))] for r in records]
        values = [v for v in values if v is not None]
        final[key] = sum(values) / len(values)
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/iamata25.yaml")
    ap.add_argument("--budget", type=int, default=None, help="label budget in percent (paper: 2, 5, 10)")
    ap.add_argument("--seed", type=int, default=None, help="paper: 1, 2, 3")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-hospitals", type=int, default=0, help="stop after the first N hospitals (quick checks)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override configuration values, e.g. --set scope=family publish_mult=0 (YAML values)")
    a = ap.parse_args()

    import yaml
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    config = Path(a.config) if Path(a.config).exists() else ROOT / a.config   # relative to here or to the repo
    cfg = Config.from_yaml(config, budget=a.budget, seed=a.seed, **overrides)
    output = Path(a.output)
    setup_logging(output)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_everything(cfg.seed)

    manifest = Path(cfg.manifest) if Path(cfg.manifest).is_absolute() else ROOT / cfg.manifest
    stream = Stream(manifest, a.data_root, cfg.budget, order=cfg.task_order)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(json.dumps(cfg.to_dict())):
        raise SystemExit(f"{output} holds a run with another configuration; choose another --output")
    save_json(cfg.to_dict(), config_path)
    backbone = build_backbone(cfg.backbone, cfg.pretrained).to(device)
    bank = ExpertBank(output / "bank")
    (output / "heads").mkdir(exist_ok=True)

    results = output / "results.jsonl"
    records = [json.loads(line) for line in results.read_text().splitlines() if line] if results.exists() else []
    finished = [r["hospital"] for r in records]
    bank.load(finished)
    logging.info("%s @%d%%, seed %d: %d hospitals, %d training images%s", cfg.stream, cfg.budget, cfg.seed,
                 len(stream), sum(len(h.train) for h in stream.hospitals),
                 f" (resuming after {len(finished)})" if finished else "")
    hospitals = stream.hospitals[:a.max_hospitals] if a.max_hospitals else stream.hospitals
    for hospital in hospitals:
        if hospital.name in finished:
            continue
        logging.info("Hospital %d/%d: %s (%s, %d classes, %d training images, %d peers)", hospital.index + 1,
                     len(stream), hospital.name, hospital.family, hospital.num_classes, len(hospital.train),
                     len(bank.peers(stream, hospital, cfg.scope)))
        record, expert, head = join(hospital, stream, bank, backbone, cfg, device)
        bank.publish(hospital.name, expert)
        torch.save(head, output / "heads" / f"{hospital.name}.pt")
        with open(results, "a") as f:
            f.write(json.dumps(record) + "\n")
        records.append(record)
        logging.info("%s done in %.0f s: test balanced accuracy %.2f, AUROC %s%s", hospital.name, record["seconds"],
                     record["curves"]["balanced_accuracy"][cfg.epochs],
                     f"{record['curves']['auroc'][cfg.epochs]:.2f}" if record["curves"]["auroc"][cfg.epochs] else "n/a",
                     f" (peer weights {record['mix_weights']})" if record["mix_weights"] else "")
    records = [json.loads(line) for line in results.read_text().splitlines() if line]
    summary = dict(stream=cfg.stream, budget=cfg.budget, seed=cfg.seed, hospitals=len(records),
                   final=summarise(records))
    save_json(summary, output / "summary.json")
    logging.info("Mean over %d hospitals: balanced accuracy %.2f | AUROC %.2f | accuracy %.2f", len(records),
                 summary["final"]["balanced_accuracy"], summary["final"]["auroc"], summary["final"]["accuracy"])


if __name__ == "__main__":
    main()
