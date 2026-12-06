"""Copy every raw GeoTIFF to a tiled, compressed GeoTIFF with identical pixel values and georeferencing.
Files already converted are skipped (delete the target to redo it)."""
import argparse
import os

import rasterio
from rasterio.shutil import copy as raster_copy

from satsr.data.config.general_configs import HR_SUFFIX, LR_SUFFIX, RAW_HR_DIR, RAW_LR_DIR, TILED_DIR
from satsr.data.config.preprocessing_configs import TILE_BLOCK_SIZE, TILE_COMPRESS, TILE_PREDICTOR
from satsr.utils.io.rasters import list_scene_files


def main():
    parser = argparse.ArgumentParser(description="convert raw GeoTIFFs to tiled GeoTIFFs")
    parser.add_argument("--compress", choices=["ZSTD", "DEFLATE"], default=TILE_COMPRESS,
                        help="use DEFLATE if this GDAL build has no ZSTD")
    args = parser.parse_args()

    scenes = list_scene_files(RAW_LR_DIR, RAW_HR_DIR, LR_SUFFIX, HR_SUFFIX)
    sources = [path for scene in scenes for path in (scene.lr_path, scene.hr_path) if path is not None]
    TILED_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):   # never write .aux.xml next to the raw files
        for src in sources:
            dst = TILED_DIR / src.name
            if dst.exists():
                continue
            partial = dst.with_name(dst.name + ".partial")    # a half-written file never carries the final name
            # Same GDAL CreateCopy as gdal_translate, without needing the GDAL command-line tools.
            raster_copy(str(src), str(partial), driver="GTiff", TILED="YES", BLOCKXSIZE=TILE_BLOCK_SIZE,
                        BLOCKYSIZE=TILE_BLOCK_SIZE, COMPRESS=args.compress, PREDICTOR=TILE_PREDICTOR,
                        BIGTIFF="IF_SAFER")
            os.replace(partial, dst)
            print("converted", dst.name)
    print("tiled files", len(list(TILED_DIR.glob("*.tif"))), "expected", len(sources))


if __name__ == "__main__":
    main()
