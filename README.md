# super_resolution

## Known limitations

- Region map (dataset_flow §4, approved 2026-12-03 from LR overlays of the 4 scenes): water = per-scene Otsu on band 4.
  Dark roofs, shadows, asphalt and cloud shadows on land fall below the threshold and are labelled water;
  clouds over sea are labelled land; some "ship" components next to cloud edges or inside dark-roof
  enclosures are not ships; ships > 500 px LR or touching a pier are not labelled ship. Sampling (F-09, > 90 %
  water) and tau_s are barely affected; the per-region metric table will mix some dark land into "water".
