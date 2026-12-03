"""Leave-one-scene-out folds (F<val scene>) plus ALL (the 4 pairs, for the final model). Per fold, from the
training scenes only: per-band scale s_b = 99.5th percentile and mean mu_b = mean(LR / s_b) of usable LR pixels,
and the training patch manifest with class-balanced sampling weights. The test scene is in no manifest."""
import numpy as np
import pandas as pd

from satsr.data.config.data_configs import NORM_PERCENTILE
from satsr.data.config.general_configs import FOLDS_DIR, MASK_USABLE, PAIRED_SCENES, PATCHES_DIR
from satsr.data.patches import sampling_weights
from satsr.utils.io.rasters import raster_env, read_array
from satsr.utils.json_logs import write_json
from satsr.utils.scenes import paired_scenes, scene_mask, train_scenes


def main():
    pairs = paired_scenes()
    with raster_env():
        usable_values = {name: read_array(scene.lr_path)[:, scene_mask(scene) == MASK_USABLE]
                         for name, scene in pairs.items()}
    patches = {name: pd.read_parquet(PATCHES_DIR / f"patches_{scene.stem}.parquet") for name, scene in pairs.items()}

    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    for fold, val in [("F" + val, val) for val in PAIRED_SCENES] + [("ALL", None)]:
        train = train_scenes(val)
        values = np.concatenate([usable_values[name] for name in train], axis=1).astype(np.float64)
        s_b = np.percentile(values, NORM_PERCENTILE, axis=1)
        mu_b = (values / s_b[:, None]).mean(axis=1)
        manifest = pd.concat([patches[name] for name in train], ignore_index=True)
        manifest["weight"] = sampling_weights(manifest["region"])
        manifest.to_parquet(FOLDS_DIR / f"{fold}_train.parquet", index=False)
        regions = {k: int(v) for k, v in manifest["region"].value_counts().items()}
        write_json(FOLDS_DIR / f"{fold}.json", {"fold": fold, "train_scenes": train, "val_scene": val,
                                                 "s_b": s_b.tolist(), "mu_b": mu_b.tolist(),
                                                 "train_patches": len(manifest), "train_regions": regions})
        print("fold", fold, "train", train, "patches", len(manifest), "s_b", [round(v, 1) for v in s_b])


if __name__ == "__main__":
    main()
