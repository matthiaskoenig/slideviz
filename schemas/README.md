Schemas of contracts shared with slidesim, copies of its `schemas/` at slidesim commit fc3d1a6, except `scene-1.schema.json`, copied byte for byte at b18b2d0 (branch feat/viewer-v1, not yet on main), which adds the optional `slide` (`name`, `um_per_px`).

- `scene-1.schema.json`: `scene/1`, with the `gmsh`, `polygons` and `lobules` mesh sources and the optional `slide` frame.
- `polygons-1.schema.json`: `polygons/1`, the tagged areas and edges `mesh/polygons.py` writes.
