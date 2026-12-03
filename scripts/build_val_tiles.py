"""Fixed validation tiles of each fold's val scene, chosen from the mask only (never from SR scores).
Written next to the fold manifests as F<val>_val_tiles.json."""
from satsr.data.config.data_configs import VAL_TILE_LR, VAL_TILE_MAX, VAL_TILE_MIN_USABLE
from satsr.data.config.general_configs import FOLDS_DIR
from satsr.data.patches import select_val_tiles
from satsr.utils.io.rasters import raster_env
from satsr.utils.json_logs import write_json
from satsr.utils.scenes import paired_scenes, scene_mask


def main():
    with raster_env():
        for val, scene in paired_scenes().items():
            tiles, m = select_val_tiles(scene_mask(scene), VAL_TILE_LR, VAL_TILE_MIN_USABLE, VAL_TILE_MAX)
            write_json(FOLDS_DIR / f"F{val}_val_tiles.json",
                       {"fold": "F" + val, "val_scene": val, "block_lr": VAL_TILE_LR, "blocks_kept_M": m,
                        "tiles": [{"row": r, "col": c, "usable_fraction": u} for r, c, u in tiles]})
            print("val tiles", "F" + val, "blocks kept", m, "selected", len(tiles))


if __name__ == "__main__":
    main()
