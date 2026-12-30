# ML

Frozen encoder (Lunit ViT-S/8) and linear heads. Own venv, runs on a GPU server.

| File | |
|---|---|
| `embed_tiles.py`, `stain_norm.py` | slide tiles to cached embeddings (`--patches` keeps the patch descriptions) |
| `train_necrosis.py`, `predict_slide.py` | tile head, leave one animal out; its predictions feed `scripts/necrosis_lumen.py` and `scripts/flatten_fields.py`, its rules the patch head |
| `train_patch_head.py`, `predict_slide_patches.py` | per-patch heads (necrosis, pre-necrosis, fat, micro-in-fat) and their maps over a whole slide |
| `head_scores.py` | every patch of an embedding cache scored by a heads folder: the gate under which the pre-necrosis head is trained |
| `embed_slides.py`, `liver_head.py` | the liver head: 200 um tile descriptions of whole slides, a liver-or-not probe on them scored per held-out animal, and the areas it cuts out of liver pieces (final masks: `scripts/liver_cuts.py`) |
| `make_model_folder.py` | a shared map model folder from a train_patch_head.py output (heads, tile geometry, stain reference, encoder weights) |

Tiles come from `scripts/export_tiles.py` and `scripts/export_field_tiles.py`, labels from `scripts/patch_labels.py`,
`scripts/field_patch_labels.py` and `scripts/fat_patch_labels.py`; `scripts/necrosis_slides.py` turns the maps into
calls and areas.

    cd ml && uv sync
    uv run python embed_tiles.py --tiles <tiles> --out <embeddings> --patches
    uv run python train_patch_head.py --cache <study> <embeddings> <labels> [mined=<mine_patches.py output>] \
        --out <heads>
    uv run python predict_slide_patches.py --heads <heads> --embeddings <embeddings> \
        --tiles <export_field_tiles.py --slide output> --out <maps>
