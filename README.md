# SlideViz

Whole-slide liver histology in napari: slides, their registration, and the readouts computed from them as layers.

## Install

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12 or 3.13
(3.14 has no `pylibCZIrw` wheel).

```bash
git clone https://github.com/matthiaskoenig/slideviz.git
cd slideviz
uv sync
```

## Data

Point it at a directory of slides with one JSON sidecar per slide, named `<stem>.json` or `<stem>.ome.json`. The
slides are the native lab files (`.czi`, `.ndpi`, `.scn`; OME-TIFF and OME-Zarr read too), each read through its
liver-only `<stem>.crop` (JSON: the lab file, a level-0 box and the liver outline). The pipeline reads RGB brightfield
only.

```bash
echo 'SLIDEVIZ_DATA=/path/to/slides' > .env   # persistent
export SLIDEVIZ_DATA=/path/to/slides          # or per session
```

Readouts are found beside the slides: `predictions/` (necrosis and pre-necrosis maps, DAB readouts, fat maps),
`flatten/` (stain flattening fields) and `stain_reference.json`.

## Use

```bash
uv run slideviz-view                          # browse slides in napari
uv run slideviz-view --data /path/to/slides   # another directory
uv run slideviz-view --no-reindex             # open the existing index

uv run slideviz-index /path/to/slides         # rebuild the index
uv run slideviz-index --schema                # the sidecar JSON Schema

uv run slideviz-run --study <study> --species mouse --substance apap --out <run> <folder>   # every pipeline step
uv run slideviz-report <run>                  # the run's HTML report
```

`slideviz-run` takes slides named `<dose>mg_<animal>_<lobe>_<stain>.<format>` and runs every step in order (slide
list, registration, necrosis map, DAB readout, results, viewer folder); `--help` lists the options.

The index is derived from the sidecars and rebuilt on every start unless `--no-reindex`.

| Variable | Meaning | Default |
|---|---|---|
| `SLIDEVIZ_DATA` | slides and their sidecars | none, must be set |
| `SLIDEVIZ_DB` | where the index is written | `~/.cache/slideviz/slides.db` |
| `SLIDEVIZ_PREDICTIONS` | readouts | `<data>/predictions` |
| `SLIDEVIZ_STAIN_REFERENCE` | stain statistics the viewer matches slides to | `<data>/stain_reference.json` |
| `SLIDEVIZ_MODEL` | necrosis model folder (`ml/make_model_folder.py`) for `slideviz-run`, `necrosis_run.py`, `fat_run.py` | a folder on the GPU server; set it or give `--model` |

## Layout

| Folder | What | Environment |
|---|---|---|
| `src/slideviz/` | readers, sidecar schema and index, analysis, viewer | this project |
| [`registration/`](registration/README.md) | serial-section registration, one command | own venv |
| [`ml/`](ml/README.md) | frozen encoder, tile and patch heads, necrosis maps | own venv, GPU |
| [`scripts/`](scripts/README.md) | the pipeline steps a reported result depends on | this project |
| `mesh/` | tagged polygons (`polygons/1`) for voxstrata's mesher | this project |
| `schemas/` | copies of voxstrata's contract schemas | |
| `tests/` | pytest, `uv run pytest` | this project |

## Known limits

- **Necrosis model:** trained on mouse APAP H&E only and applied to rat and to the liver lobes as it is. Against
  the hand-drawn polygons its area differs by 7.2 points (necrosis map) and 4.5 points (tile model); the polygons
  stop short of the necrosis edge.
- **Pre-necrosis:** a head for the treated liver lobe mice; on the other slide sets it is not good enough yet.
- **DAB readout:** relative per slide: a pixel is positive where its DAB exceeds the midpoint of the low and high
  level around it, measured on raw pixels (the flattening fields change the display only). It measures where a stain
  lies and how wide its zone is, the protein amount stays unmeasured.
- **Fat:** the split into macro and micro is uncertain by a few points. The micro cutoff is weakly identified: on
  the 38 labelled fields the error stays between 2.3 and 2.6 points over the whole range of cutoffs, and a shift of
  the tile grid by 3 px moved the chosen cutoff.
- **Registration:** every pair registers and gets a grade (`src/slideviz/analysis/outline.py`); a low grade stays in
  the slide tables, marked; `species_readout.py tables` leaves Bad pairs out by default (`--min-grade Fair`) and
  names them in `left_out`. Hand landmarks cover the mouse dose series only; one CYP2E1 section (158mg_m4) is distorted.
- **HMGB1:** a neighbouring section; section offset and registration error land at the necrosis edge.
- **Input:** RGB brightfield. Tile and map sizes are set in µm and derived from the recorded pixel size.
- **Reproducing maps:** the encoder's batch size changes the patch descriptions by about 0.1 %; the scripts keep
  their defaults fixed. The maps need a GPU; the rat depth table needs about 96 GB per slide.
- **Encoder:** Lunit ViT-S/8, weights under a non-commercial licence.
