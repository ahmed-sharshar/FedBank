"""The hospital's panel: a small, class-balanced, deterministic set of its own labelled training images.

FedBank measures everything it needs before training on this panel (at most 640 images): the second moments C_t of
the inputs of every adapted matrix (Read, Learn, Publish), the loss gradient G of every adapted matrix (Learn) and
the head's initial step. The panel is split in three disjoint parts, T (128 images), G1 and G2 (256 each, matched
class-balanced pairs); smaller hospitals shrink all three in the same 1:2:2 ratio. FedBank uses the three parts
together, except for the gradient G, which is measured on G1 + G2.

The panel is a hash-ranked function of the hospital's training records and canonical identity, so it is the same
in every run and in any joining order.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from . import data as D

#: Salt of the panel hash. It fixes which training images form the panels; changing it changes the panels (and the
#: results), so it is kept as used for the paper.
PANEL_SALT = "reliability-weighted-ga-balanced-receiver-panels-v1"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def select_panels(records, classes, *, task_id: int, seed: int, head_images: int = 128, gradient_images: int = 256,
                  small_tasks: bool = True):
    """Disjoint panels T, G1 and G2 from (path, label) records.

    G1 and G2 take two different images of the same classes in class-balanced rounds; T takes the remaining images
    round-robin over the classes. When a hospital is too small for 128/256/256 images (``small_tasks``) the budget
    shrinks in the same 1:2:2 ratio, without replacement. ``task_id`` and the labels are the hospital's canonical
    (stream-independent) identity.
    """
    records = tuple((str(path), int(label)) for path, label in records)
    classes = tuple(int(c) for c in classes)
    by_class = defaultdict(list)
    for record in records:
        by_class[record[1]].append(record)
    smallest = min(map(len, by_class.values()))
    if set(by_class) != set(classes) or smallest < (1 if small_tasks else 2):
        raise ValueError("every class needs training images (two, outside small-task mode)")
    # a hospital whose classes all have a single image: G1/G2 alternate over a hashed class order instead
    all_singleton = small_tasks and smallest == 1 and max(map(len, by_class.values())) == 1
    if small_tasks:
        if len(records) < head_images + 2 * gradient_images:
            head_images = min(head_images, max(1, len(records) // 5))
        gradient_images = min(gradient_images, (len(records) - head_images) // 2,
                              (len(records) // 2) if all_singleton
                              else sum(len(images) // 2 for images in by_class.values()))
    task_seed = int(digest([PANEL_SALT, seed, task_id, "task"])[:15], 16)

    def rank(domain, value):
        return digest([PANEL_SALT, task_seed, domain, value])

    roles = {"T": [], "G1": [], "G2": []}
    gradient_classes = sorted(classes, key=lambda y: (rank("gradient-class", y), y))[:gradient_images]
    gradient_records = {y: sorted(by_class[y], key=lambda r: (rank("gradient-image", r), r)) for y in gradient_classes}
    rounds = max(len(images) // 2 for images in gradient_records.values()) if small_tasks else 1
    if all_singleton:
        ordered = sorted(classes, key=lambda y: (rank("gradient-class", y), y))
        for i in range(gradient_images):
            roles["G1"].append(by_class[ordered[2 * i]][0])
            roles["G2"].append(by_class[ordered[2 * i + 1]][0])
        rounds = 0
    for round_id in range(rounds):
        for y in gradient_classes:
            images = gradient_records[y]
            if 2 * round_id + 1 < len(images) and len(roles["G1"]) < gradient_images:
                roles["G1"].append(images[2 * round_id])
                roles["G2"].append(images[2 * round_id + 1])
    used = {p for key in ("G1", "G2") for p, _ in roles[key]}
    remaining = {y: sorted((r for r in by_class[y] if r[0] not in used), key=lambda r: (rank("head-image", r), r))
                 for y in classes}
    head_classes = sorted(classes, key=lambda y: (rank("head-class", y), y))
    for round_id in range(max(map(len, remaining.values()))):
        for y in head_classes:
            if round_id < len(remaining[y]) and len(roles["T"]) < head_images:
                roles["T"].append(remaining[y][round_id])
    if len(roles["T"]) != head_images:
        raise ValueError("not enough training images for disjoint head and gradient panels")
    return {key: tuple(value) for key, value in roles.items()}


def build_panels(stream, hospital, cfg):
    """{"T", "G1", "G2"}: lists of (images, labels) batches (evaluation transform, labels within the hospital).

    The hash ranks images by an identifier (``panel_key_prefix`` + the path inside the hospital's directory, the
    image's name when the paper's panels were drawn) and by the hospital's canonical labels, so every hospital gets
    exactly the paper's panels whatever the data root or the joining order."""
    shift = hospital.canonical_class_start
    cut = len(hospital.name) + 1                                        # paths are <hospital name>/<rest>
    path_of = {f"{hospital.panel_key_prefix}/{p[cut:]}": p for p, _ in hospital.train}
    roles = select_panels([(f"{hospital.panel_key_prefix}/{p[cut:]}", y + shift) for p, y in hospital.train],
                          range(shift, shift + hospital.num_classes), task_id=hospital.canonical_id, seed=cfg.seed,
                          small_tasks=cfg.small_task_panels)
    return {key: list(D.feature_loader(stream, hospital, [(path_of[k], y - shift) for k, y in rows], cfg,
                                       cfg.panel_batch_size))
            for key, rows in roles.items()}
