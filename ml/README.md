# ML

Frozen encoder (Lunit ViT-S/8) and linear heads. Own venv, runs on GPU server.

| File | |
|---|---|
| `extract_embeddings.py`, `train_linear_head.py` | HepatoBench baseline (its data deleted from gpu1, 10 Dec 2026) |
| `embed_tiles.py`, `stain_norm.py` | slide tiles to cached embeddings (`--patches` keeps the patch descriptions) |
| `train_necrosis.py`, `predict_slide.py`, `predict_unlabelled.py` | tile head, leave one animal out |
| `train_patch_head.py`, `predict_slide_patches.py` | the necrosis map: per-patch head over a whole slide |
| `head_scores.py` | every patch of an embedding cache scored by a heads folder: the gate under which the pre-necrosis head is trained |
| `make_model_folder.py` | a shared map model folder from a train_patch_head.py output (heads, tile geometry, stain reference, encoder weights) |
| `fat_head.py` | the fat head: held-out scores per gold field, one head on every labelled animal, its map of the gold fields |

Tiles come from `scripts/export_tiles.py` and `scripts/export_field_tiles.py`, labels from
`scripts/patch_labels.py`; `scripts/necrosis_slides.py` turns the maps into calls and areas.

    cd ml && uv sync
    uv run python embed_tiles.py --tiles <tiles> --out <embeddings> --patches
    uv run python train_patch_head.py --cache <study> <embeddings> <labels> [mined=<mine_patches.py output>] \
        --out <heads>
    uv run python predict_slide_patches.py --heads <heads> --embeddings <embeddings> \
        --tiles <export_field_tiles.py --slide output> --out <maps>
