# Scripts

The pipeline steps a reported result depends on; the last three rows prepare scenes for the simulator (voxstrata).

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
| `flatten_fields.py`, `dab_readout.py` | stain flattening fields, then the DAB readout of every IHC stain |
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
