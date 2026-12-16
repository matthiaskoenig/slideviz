# Registration

Serial sections registered onto a reference per block: outline rigid (`outline_register.py`), a joint pick of the
block's turns (`joint_turns.py`), then DeepFlow non-rigid (`nonrigid_register.py`). `pipeline.py` runs all three for
every block and writes the transform and the field into sidecar copies under `<run>/slides/`. The reference is the
block's slide of the first stain in `--reference`, an ordered stain list (default `he`). `liver_call.py` calls each
stain piece liver by where it lands on its reference's liver.

Own venv (`valis-wsi` needs `numpy<2`):

    cd registration && uv sync

From the repo root:

    uv run python registration/pipeline.py all --slides <slides> --out <run> --jobs 10 [--reference he,cyp3a4]
