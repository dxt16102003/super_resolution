"""Decide whether the registration flags are used to drop patches, from the existing shifts tables and masks.

On land/mixed patches, compare the median usable (code 0) fraction of flagged vs not-flagged patches. If the
flagged ones are lower by >= FLAG_RULE_MIN_GAP in at least FLAG_RULE_MIN_SCENES scenes, the flags mostly follow
masked change rather than misregistration and are not used; otherwise flagged patches are dropped in every
scene. Writes flag_filter_decision.json, read by extract_patches."""
import pandas as pd

from satsr.data.config.data_configs import PATCH_LR, REGION_LAND_PATCH, REGION_WATER_PATCH
from satsr.data.config.general_configs import FLAG_DECISION_PATH, REGIONS_DIR, SHIFTS_DIR
from satsr.data.config.preprocessing_configs import FLAG_RULE_CODES, FLAG_RULE_MIN_GAP, FLAG_RULE_MIN_SCENES
from satsr.data.patches import patch_water_fraction, region_class
from satsr.utils.io.rasters import raster_env, read_array
from satsr.utils.json_logs import write_json
from satsr.utils.scenes import paired_scenes, scene_mask


def scene_stats(scene):
    """Flag share per region class, and median code fractions of flagged vs not-flagged land/mixed patches."""
    shifts = pd.read_parquet(SHIFTS_DIR / f"shifts_{scene.stem}.parquet")
    mask = scene_mask(scene)
    regions = read_array(REGIONS_DIR / f"{scene.stem}_regions_lr.tif")[0]
    rows = []
    for p in shifts.itertuples():
        patch_mask = mask[p.row:p.row + PATCH_LR, p.col:p.col + PATCH_LR]
        water = patch_water_fraction(regions, p.row, p.col, PATCH_LR)
        rows.append({"flag": bool(p.drop_flag), "region": region_class(water, REGION_WATER_PATCH, REGION_LAND_PATCH),
                     **{f"code{c}": float((patch_mask == c).mean()) for c in FLAG_RULE_CODES}})
    df = pd.DataFrame(rows)
    land_mixed = df[df["region"].isin(["land", "mixed"])]
    out = {"flag_fraction_by_region": {r: float(g["flag"].mean()) for r, g in df.groupby("region")}}
    for name, group in (("flagged", land_mixed[land_mixed["flag"]]), ("not_flagged", land_mixed[~land_mixed["flag"]])):
        out[name] = {"patches": len(group),
                     **{f"median_code{c}": float(group[f"code{c}"].median()) if len(group) else None
                        for c in FLAG_RULE_CODES}}
    flagged, not_flagged = out["flagged"]["median_code0"], out["not_flagged"]["median_code0"]
    measured = flagged is not None and not_flagged is not None
    out["code0_gap_points"] = 100 * (not_flagged - flagged) if measured else None
    out["flagged_lower_by_10_points"] = measured and not_flagged - flagged >= FLAG_RULE_MIN_GAP
    return out


def main():
    with raster_env():
        stats = {name: scene_stats(scene) for name, scene in paired_scenes().items()}
    n_scenes = sum(s["flagged_lower_by_10_points"] for s in stats.values())
    apply_filter = n_scenes < FLAG_RULE_MIN_SCENES
    write_json(FLAG_DECISION_PATH, {"scenes_meeting_condition": n_scenes, "apply_flag_filter": apply_filter,
                                    "stats": stats})
    print("flag filter", "code0 gap (points)", {name: s["code0_gap_points"] for name, s in stats.items()},
          "scenes meeting the rule", n_scenes, "apply_flag_filter", apply_filter)


if __name__ == "__main__":
    main()
