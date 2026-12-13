"""Build a shared map model folder from a train_patch_head.py output: heads, tile geometry, stain reference, encoder
weights, model.json and a README.

    cd ~/Projects/slideviz/ml && uv run --no-sync python make_model_folder.py --heads <train_patch_head.py output> \
        --out /data/slideviz/models/<name> --name "<what the heads map>" [--stain-reference <stain_stats.py output>]

predict_slide_patches.py needs only this folder: the heads (one per held-out animal), the pixel size and edge of the
training tiles, the stain reference, and the Lunit encoder in a Hugging Face cache (HF_HUB_CACHE=<out>/hf,
HF_HUB_OFFLINE=1), so nothing downloads at run time. Heads whose record lists their caches (train_patch_head.py with
several caches or --stages) also get the caches in model.json: per cache its study, kind, animals, training slides
with their animals and how its tiles were coloured, so a training slide is scored by its own held-out head without
the training data. Stage heads add stages, stage_label, stage_scores and the cascade. The stain reference is the
matched caches' reference when any cache was matched (--stain-reference must then be that file or have its sha256),
else the one given, for slides outside training; none is copied when neither applies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HF = Path("/data/slideviz/models/necrosis_map_2026-11-22/hf/models--1aurent--vit_small_patch8_224.lunit_dino")
LICENCE = "The Lunit weights are for non-commercial research use (Lunit licence)."


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_entries(results: dict) -> list[dict]:
    """Per training cache: study, kind, folders, animals, training slides with their animals, colour and score files."""
    entries = []
    for k, c in enumerate(results["caches"]):
        meta = json.loads((Path(c["embeddings"]) / "embeddings_meta.json").read_text())
        manifest = Path(c.get("source_manifest") or meta["source_manifest"])
        slides: dict[str, str] = {}
        for row in json.loads(manifest.read_text())["tiles"]:
            if slides.setdefault(row["slide"], row["animal"]) != row["animal"]:
                raise SystemExit(f"cache {k}: {manifest} names two animals for {row['slide']}")
        reference = meta.get("stain_reference")
        matched = bool(meta.get("stain_matched"))
        found = sha256(Path(reference)) if matched and reference and Path(reference).exists() else None
        recorded = c.get("stain_reference_sha256") or found
        if matched and (recorded is None or (found is not None and found != recorded)):
            raise SystemExit(f"cache {k} was matched onto {reference}, missing or unlike the sha256 its record holds")
        entries.append({"study": c["study"], "kind": c.get("kind"), "embeddings": c["embeddings"],
                        "labels": c["labels"], "labels_file": c.get("labels_file", "patch_labels.npy"),
                        "source_manifest": str(manifest), "animals": sorted(set(slides.values())),
                        "slides": dict(sorted(slides.items())), "stain_matched": matched,
                        "stain_reference": reference if matched else None,
                        "stain_reference_sha256": recorded if matched else None,
                        "scores": c["scores"] if isinstance(c["scores"], list) else [c["scores"]]})
    return entries


def pick_reference(entries: list[dict] | None, given: Path | None) -> Path | None:
    """The stain reference to copy: the matched caches' reference when any cache was matched, else the given one."""
    matched = sorted({e["stain_reference_sha256"] for e in entries or [] if e["stain_matched"]})
    if len(matched) > 1:
        raise SystemExit("the caches were matched onto different references; one folder takes one reference")
    if not matched:
        return given
    if given is not None:
        if sha256(given) != matched[0]:
            raise SystemExit(f"{given} is not the reference the matched caches used (sha256 {matched[0][:16]}...)")
        return given
    path = next(Path(e["stain_reference"]) for e in entries if e["stain_matched"])
    if not path.exists() or sha256(path) != matched[0]:
        raise SystemExit(f"the matched caches' reference {path} is missing or changed; give it as --stain-reference")
    return path


def readme(model: dict) -> str:
    """The folder's README from model.json."""
    stages = model.get("stage_label") or ["necrosis"]
    lines = [f"# {model['name']}", "",
             (f"Frozen encoder {model['encoder']} and linear heads on its {model['grid'][0]} x {model['grid'][1]} "
              f"patch descriptions of {model['tile']['tile_um']:.0f} um tiles at {model['tile']['um_per_px']:.4f} "
              f"um/px; {model['heads']} heads, one fitted without each training animal; stages: {', '.join(stages)}."),
             ""]
    if model.get("caches"):
        for e in model["caches"]:
            colour = "matched" if e["stain_matched"] else "raw"
            lines.append(f"- training cache {e['study']} ({e['kind'] or 'labels'}, {colour} tiles): "
                         f"{len(e['animals'])} animals, {len(e['slides'])} slides")
        lines.append("")
        lines.append(f"A training slide: {model['training_slide_rule']}. Any other slide: {model['new_slide_rule']}.")
    else:
        lines.append(f"Every slide: {model['new_slide_rule']}.")
    lines += ["", "- heads.npz: the heads (mean, scale, coef, intercept, cutoff per animal; stage_* per stage)",
              "- model.json: tile geometry, encoder settings, caches, checksums, sources",
              "- stain_reference.json: the colour target tiles are matched onto (Reinhard in LAB), where present",
              ("- hf/: the encoder weights as a Hugging Face cache; run with HF_HUB_CACHE=<this folder>/hf and "
               "HF_HUB_OFFLINE=1"), "", LICENCE, ""]
    return "\n".join(lines)


def main() -> None:
    """Copy the files, write model.json and the README, list every file with its checksum."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", type=Path, required=True, help="train_patch_head.py output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True, help="what the heads map and from which labels, one line")
    parser.add_argument("--stain-reference", type=Path, default=None,
                        help="stain_stats.py output for slides outside training; the matched caches' by default")
    parser.add_argument("--hf", type=Path, default=HF, help="the encoder's Hugging Face cache folder")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; give a new name")

    results = json.loads((args.heads / "patch_head_results.json").read_text())
    entries = cache_entries(results) if "caches" in results else None
    reference = pick_reference(entries, args.stain_reference)
    labels_dir, embeddings_dir = Path(results["inputs"]["labels"]), Path(results["inputs"]["embeddings"])
    geometry = json.loads((labels_dir / "patch_labels_meta.json").read_text())["geometry"]
    embedded = json.loads((embeddings_dir / "embeddings_meta.json").read_text())

    args.out.mkdir(parents=True)
    shutil.copy2(args.heads / "heads.npz", args.out / "heads.npz")
    if reference is not None:
        shutil.copy2(reference, args.out / "stain_reference.json")
    shutil.copytree(args.hf, args.out / "hf" / args.hf.name, symlinks=True)

    heads = np.load(args.out / "heads.npz")
    um_per_px = float(np.median(list(geometry["um_per_px"].values())))
    (size_px,) = geometry["size_px"]
    staged = "stages" in heads.files
    model = {
        "name": args.name,
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "encoder": str(heads["encoder"]), "grid": heads["grid"].tolist(), "heads": len(heads["animals"]),
        "animals": heads["animals"].tolist(), "heads_code": str(heads["code"]),
        "input_px": embedded["input_px"], "patch_dtype": embedded["patches"]["dtype"],
        "stain_matched_training": (any(e["stain_matched"] for e in entries) if entries is not None
                                   else embedded["stain_matched"]),
        "timm": embedded["timm"],
        "tile": {"um_per_px": um_per_px, "size_px": size_px, "tile_um": size_px * um_per_px,
                 "level": geometry["level"], "input": geometry["input"]},
        "new_slide_rule": ("per stage the mean score of all heads, cutoff the mean of theirs" if staged
                           else "mean score of all heads, cutoff the mean of theirs"),
        "training": {"heads_dir": str(args.heads), "labels": str(labels_dir), "embeddings": str(embeddings_dir),
                     "hard_negatives": results.get("hard_negatives"), "split": results.get("split"),
                     "mean_absolute_area_error": results.get("mean_absolute_area_error")},
        "files": {},
    }
    if entries is not None:
        model["training"].update(summary=results.get("summary"), flags=results.get("flags"),
                                 cutoff_rule=results.get("cutoff_rule"))
        model["caches"] = entries
        model["training_slide_rule"] = ("a slide listed in a cache's slides, or with stage heads a slide whose tiles "
                                        "name one training animal (as such or with its dose in front, 281mg_m3) at "
                                        "the dose heads.npz records, is scored by the head fitted without that "
                                        "animal, against that head's cutoff, per stage")
    if staged:
        model.update(stages=[str(s) for s in heads["stages"]], stage_label=[str(s) for s in heads["stage_label"]],
                     stage_scores=[str(s) for s in heads["stage_scores"]],
                     cascade=str(heads["cascade"]) if "cascade" in heads.files else None)
    (args.out / "README.md").write_text(readme(model))
    for path in sorted(p for p in args.out.rglob("*") if p.is_file() and not p.is_symlink()):
        model["files"][str(path.relative_to(args.out))] = sha256(path)
    (args.out / "model.json").write_text(json.dumps(model, indent=1) + "\n")
    print(json.dumps({k: model[k] for k in ("encoder", "heads", "tile", "files")}, indent=1))


if __name__ == "__main__":
    main()
