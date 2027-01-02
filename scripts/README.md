# Scripts

The pipeline steps a reported result depends on; `mesh_inputs.py` and `write_scene.py` prepare scenes for the
simulator (voxstrata), `wall_class_check.py` checks the lumen classes they use.

| Script | |
|---|---|
| `lobe_slides.py` | whole slides cut into one `.crop` slide per liver lobe, and sheets to name the lobes from |
| `liver_cuts.py` | liver masks after the hand calls: whole reference pieces called by hand, then the checked cuts of the liver head (`ml/liver_head.py`) |
| `liver_slides.py` | one liver-only `.crop` slide per scan, read by every later step |
| `export_polygons.py`, `export_tiles.py`, `patch_labels.py` | annotations to training tiles and patch labels |
| `mine_patches.py` | training patches a necrosis call marks on slides without necrosis, added to the training as not necrotic |
| `field_patch_labels.py` | tiles and per-patch labels from labelled square fields |
| `export_field_tiles.py` | overlapping tiles over a whole slide or a field |
| `necrosis_lumen.py`, `necrosis_slides.py` | lumen masks (from `ml/predict_slide.py` predictions), then the necrosis map's calls and areas |
| `necrosis_run.py` | necrosis maps and calls of every H&E in a folder, by the model folder or by the heads fitted without the animal |
| `necrosis_regions.py` | the necrotic regions of every slide from the calls: number, sizes and the share of the necrosis in the largest region |
| `flatten_fields.py`, `dab_readout.py` | display flattening fields (`flatten/`, read by the viewer only); the DAB readout of every IHC stain on raw pixels; with a necrosis map also `circles.tsv`, the necrotic and the positive share per 600 µm circle, and their rank correlation per slide in the run record |
| `readout_run.py` | the DAB readout and the results table of a slide set on an existing registration run and necrosis run |
| `species_readout.py` | DAB readout of the species set on its H&E grid: stained share, GS zones, lobules and stain profiles |
| `zonation_layers.py`, `zonation_profiles.py` | zonation landscape and lobule borders per DAB slide, then stain profiles along the lobule position |
| `rat_readouts/` | rat readouts around the necrosis map's edge (red cells, HMGB1, CYP1A2): `rat_readout.py` per block, `counting_runs.py` and `summarise.py` over all, `area_depth.py` the depth of the necrotic areas, helpers `common.py` and `rat_rules.py` |
| `fat_patch_labels.py` | patch labels of the fat head and the micro-in-fat head from the labelled fields, their patch descriptions and the vessel patches added as not fat |
| `fat_run.py` | fat and micro-in-fat maps of every H&E in a folder, by the heads fitted without the animal |
| `steatosis_cutoffs.py` | the shared fat and micro cutoffs, chosen on the labelled fields with each animal held out |
| `steatosis_slides.py` | whole-slide fat of the species H&E, macro and micro on the measured liver, with a focus flag |
| `lobe_readout.py` | the final pre-necrosis call and pre-necrotic share of every Jena H&E lobe beside its necrotic share |
| `lobe_liver_shares.py`, `lobe_stats.py` | liver-only positive and necrotic shares per H&E lobe from the checked lobe labels, then the lobe and animal tables, group tests, lobe effects and correlations |
| `landmarks.py` | hand landmarks for registration error |
| `mesh_inputs.py` | outline, lumina with their zonation classes, necrosis map and CYP2E1 map of a field or section on one grid, for `mesh/` |
| `write_scene.py` | scene.json and the zonation, CYP2E1 and necrosis maps (Zarr) of tagged polygons (`--polygons`, `mesh/polygons.py` output, `--size-um SMALL:LARGE`), meshed by voxstrata; names the slide frame (`slide.name` the H&E slide of the lobules file, `slide.um_per_px` its level-0 pixel size read from the slide in `--slides`) |
| `wall_class_check.py` | portal and central lumen classes on dosed slides: counts by class, lumina at the necrosis |

## Run order per project

Each project runs from its lab files into one run folder `<run>`. `<work>` holds the working `.crop` slides with their
sidecars, `<masks>` the checked liver masks, `<model>` the necrosis model folder (`ml/make_model_folder.py`). Commands
run from the repository root; `ml/` scripts run inside `ml/` with its own environment. The first two steps are the
same everywhere:

    uv run python scripts/liver_slides.py --slides <work> --masks <masks> --out <run>/crops
    uv run python registration/pipeline.py all --slides <run>/crops --out <run>/registration

### Mouse dose series (H&E, CYP2E1)

Stored inputs: the necrosis model folder (tile pixel size and encoder for step 4), training tiles, patch labels, the
calls the mined patches come from, lumen maps.

| Step | Script | Writes |
|---|---|---|
| 1 | `ml/embed_tiles.py --patches` | patch descriptions of the training tiles |
| 2 | `mine_patches.py` | wrong marks on slides without necrosis, as not necrotic |
| 3 | `ml/train_patch_head.py` | one head per held-out animal |
| 4 | `necrosis_run.py --heads --embeddings --lumen --model` | necrosis maps, calls and areas, each slide by the head fitted without its animal |
| 5 | `readout_run.py` | CYP2E1 readout on the H&E grid and the results table |
| 6 | `necrosis_regions.py` | necrotic regions per slide |

Also on the dose series: `zonation_layers.py --stain cyp2e1` and `zonation_profiles.py --stain cyp2e1` on
`<run>/registration/slides` (lobules and CYP2E1 profiles), `flatten_fields.py` (display fields for `flatten/`, from
the stored tile-head predictions), `landmarks.py score` (registration error against the stored landmarks).

### Rat machine perfusion (H&E, CYP1A2, HMGB1)

Stored inputs: the necrosis model folder.

| Step | Script | Writes |
|---|---|---|
| 1 | `necrosis_run.py --model` | necrosis maps, calls and areas |
| 2 | `readout_run.py` | DAB readout of CYP1A2 and HMGB1 and the results table |
| 3 | `rat_readouts/rat_readout.py`, once per H&E | red cells, HMGB1 and CYP1A2 in bands around the necrosis |
| 4 | `rat_readouts/counting_runs.py`, `summarise.py`, `area_depth.py` | tables over all blocks |

### Mouse liver lobes (H&E and IHC stains per lobe)

Stored inputs: the necrosis model folder and its heads, the pre-necrosis field tiles with their checked classes and
stain reference, the checked lobe labels, the keep table. The lobe slides come from `lobe_slides.py`; registration
runs with `--reference he,cyp3a4`.

| Step | Script | Writes |
|---|---|---|
| 1 | `ml/embed_tiles.py --patches`, as scanned and with `--stain-reference` | patch descriptions of the field tiles |
| 2 | `ml/head_scores.py` | necrosis scores of the field patches, the gate of the training |
| 3 | `ml/train_patch_head.py` | pre-necrosis heads, one per held-out animal |
| 4 | `necrosis_run.py --model` | necrosis maps, calls and areas |
| 5 | `necrosis_run.py --heads --embeddings --model` | pre-necrosis maps and calls |
| 6 | `lobe_readout.py` | final pre-necrosis call and shares per lobe |
| 7 | `readout_run.py` | DAB readout of every IHC stain and the results table |
| 8 | `lobe_liver_shares.py`, `lobe_stats.py` | shares per lobe, lobe and animal tables, group tests |

`lobe_liver_shares.py --run` reads `<run>/necrosis/calls` and the readout files in `<run>/view/predictions`, the
layout `slideviz-run` writes; after `readout_run.py --out <out>`, link `<out>/readout` there.

### Species steatosis (H&E and five IHC stains)

Stored inputs: the labelled fat fields (tiles, field table, checked masks), the encoder of the model folder, the
animal table, the keep table.

| Step | Script | Writes |
|---|---|---|
| 1 | `species_readout.py measure`, `profiles`, `tables` | stained share, GS zones, lobules and stain profiles per slide |
| 2 | `ml/embed_tiles.py --patches` | patch descriptions of the field tiles |
| 3 | `fat_patch_labels.py` | patch labels of the fat head and the micro-in-fat head |
| 4 | `ml/train_patch_head.py`, once per head | heads, one per held-out animal |
| 5 | `fat_run.py --fat --micro --model` | fat and micro-in-fat maps of every H&E |
| 6 | `steatosis_cutoffs.py` | the two cutoffs, chosen on the labelled fields |
| 7 | `steatosis_slides.py` | fat, macro and micro per slide, with a focus flag |

`slideviz-run` (see the top README) runs slide list, registration, necrosis map, DAB readout, results and the viewer
folder for a new folder of slides with the model folder.
