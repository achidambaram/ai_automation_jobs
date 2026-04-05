from __future__ import annotations

import io
from typing import Tuple

import numpy as np
import pandas as pd
import requests

from .config import (
    AIOE_FILE,
    AIOE_URL,
    ABILITIES_FILE,
    OCCUPATIONS_FILE,
    OCCUPATION_LOOKUP_FILE,
    ONET_ABILITIES_URL,
    ONET_OCCUPATIONS_URL,
    TRAINING_FILE,
    DATA_DIR,
)
from .utils import ensure_dirs


def download_file(url: str, destination) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    destination.write_bytes(response.content)


def fetch_raw_data() -> None:
    ensure_dirs([DATA_DIR])
    download_file(ONET_ABILITIES_URL, ABILITIES_FILE)
    download_file(ONET_OCCUPATIONS_URL, OCCUPATIONS_FILE)
    download_file(AIOE_URL, AIOE_FILE)


def _normalize_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    min_v, max_v = s.min(), s.max()
    if pd.isna(min_v) or pd.isna(max_v) or max_v == min_v:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - min_v) / (max_v - min_v)


def _ability_category(name: str) -> str:
    cognitive = {
        "Deductive Reasoning", "Inductive Reasoning", "Category Flexibility", "Information Ordering",
        "Problem Sensitivity", "Fluency of Ideas", "Originality", "Memorization", "Mathematical Reasoning",
        "Number Facility", "Oral Comprehension", "Written Comprehension", "Oral Expression",
        "Written Expression", "Speech Recognition", "Speech Clarity", "Near Vision", "Far Vision",
        "Visualization", "Selective Attention", "Time Sharing", "Auditory Attention",
    }
    psychomotor = {
        "Multilimb Coordination", "Rate Control", "Reaction Time", "Response Orientation",
        "Speed of Limb Movement", "Wrist-Finger Speed", "Finger Dexterity", "Manual Dexterity",
        "Control Precision", "Arm-Hand Steadiness", "Explosive Strength", "Dynamic Strength",
        "Static Strength", "Trunk Strength", "Stamina", "Extent Flexibility", "Dynamic Flexibility",
        "Gross Body Coordination", "Gross Body Equilibrium"
    }
    sensory = {"Peripheral Vision", "Depth Perception", "Glare Sensitivity", "Night Vision", "Sound Localization"}
    if name in cognitive:
        return "cognitive"
    if name in psychomotor:
        return "psychomotor"
    if name in sensory:
        return "sensory_perceptual"
    return "other"


def build_training_dataset() -> pd.DataFrame:
    abilities = pd.read_csv(ABILITIES_FILE, sep="\t")
    occupations = pd.read_csv(OCCUPATIONS_FILE, sep="\t")
    aioe_occ = pd.read_excel(AIOE_FILE, sheet_name="Appendix A")
    aioe_ability = pd.read_excel(AIOE_FILE, sheet_name="Appendix E")

    abilities = abilities.rename(columns={
        "O*NET-SOC Code": "onet_soc_code",
        "Element Name": "ability_name",
        "Scale ID": "scale_id",
        "Data Value": "data_value",
    })
    abilities["soc_code"] = abilities["onet_soc_code"].astype(str).str.slice(0, 7)
    abilities["ability_name"] = abilities["ability_name"].astype(str).str.strip()
    abilities["scale_id"] = abilities["scale_id"].astype(str).str.strip()

    abilities = abilities[abilities["scale_id"].isin(["IM", "LV"])].copy()
    abilities["data_value"] = pd.to_numeric(abilities["data_value"], errors="coerce")
    abilities = abilities.dropna(subset=["soc_code", "ability_name", "data_value"])

    aioe_occ = aioe_occ.rename(columns={"SOC Code": "soc_code", "Occupation Title": "aioe_title", "AIOE": "aioe_target"})
    aioe_occ["soc_code"] = aioe_occ["soc_code"].astype(str).str.strip()

    aioe_ability = aioe_ability.rename(columns={
        "O*NET Abilities": "ability_name",
        "Ability-Level AI Exposure": "ability_exposure"
    })
    aioe_ability["ability_name"] = aioe_ability["ability_name"].astype(str).str.strip()
    aioe_ability["ability_exposure"] = pd.to_numeric(aioe_ability["ability_exposure"], errors="coerce")

    abilities = abilities.merge(aioe_ability, on="ability_name", how="left")
    abilities["ability_exposure"] = abilities["ability_exposure"].fillna(0.0)

    pivot = abilities.pivot_table(
        index="soc_code",
        columns=["ability_name", "scale_id"],
        values="data_value",
        aggfunc="mean"
    )
    pivot.columns = [f"{ability}__{scale}" for ability, scale in pivot.columns]
    pivot = pivot.reset_index()

    # Derived aggregates
    im_cols = [c for c in pivot.columns if c.endswith("__IM")]
    lv_cols = [c for c in pivot.columns if c.endswith("__LV")]

    for col in im_cols + lv_cols:
        pivot[col] = pd.to_numeric(pivot[col], errors="coerce")

    pivot[im_cols] = pivot[im_cols].apply(_normalize_series)
    pivot[lv_cols] = pivot[lv_cols].apply(_normalize_series)

    pivot["mean_importance"] = pivot[im_cols].mean(axis=1)
    pivot["std_importance"] = pivot[im_cols].std(axis=1).fillna(0.0)
    pivot["high_importance_count"] = (pivot[im_cols] >= 0.60).sum(axis=1)

    for ability in [c.rsplit("__", 1)[0] for c in im_cols]:
        im_col = f"{ability}__IM"
        lv_col = f"{ability}__LV"
        if lv_col in pivot.columns:
            pivot[f"{ability}__IMxLV"] = pivot[im_col] * pivot[lv_col]

    cat_map = {name: _ability_category(name) for name in abilities["ability_name"].dropna().unique()}
    for category in ["cognitive", "psychomotor", "sensory_perceptual", "other"]:
        cat_im_cols = [f"{name}__IM" for name, cat in cat_map.items() if cat == category and f"{name}__IM" in pivot.columns]
        cat_lv_cols = [f"{name}__LV" for name, cat in cat_map.items() if cat == category and f"{name}__LV" in pivot.columns]
        if cat_im_cols:
            pivot[f"{category}_im_mean"] = pivot[cat_im_cols].mean(axis=1)
        if cat_lv_cols:
            pivot[f"{category}_lv_mean"] = pivot[cat_lv_cols].mean(axis=1)

    weighted_index = abilities.copy()
    weighted_index["weighted_component"] = weighted_index["data_value"] * weighted_index["ability_exposure"]
    occ_exposure = weighted_index.groupby("soc_code").agg(
        weighted_exposure_sum=("weighted_component", "sum"),
        total_weight=("data_value", "sum")
    ).reset_index()
    occ_exposure["weighted_exposure_index"] = np.where(
        occ_exposure["total_weight"] > 0,
        occ_exposure["weighted_exposure_sum"] / occ_exposure["total_weight"],
        0.0,
    )

    occupation_lookup = occupations.rename(columns={
        "O*NET-SOC Code": "onet_soc_code",
        "Title": "occupation_title",
        "Description": "description",
    }).copy()
    occupation_lookup["soc_code"] = occupation_lookup["onet_soc_code"].astype(str).str.slice(0, 7)
    occupation_lookup = occupation_lookup[["soc_code", "occupation_title", "description"]].drop_duplicates("soc_code")

    merged = pivot.merge(aioe_occ, on="soc_code", how="inner")
    merged = merged.merge(occupation_lookup, on="soc_code", how="left")
    merged = merged.merge(occ_exposure[["soc_code", "weighted_exposure_index"]], on="soc_code", how="left")
    merged["occupation_title"] = merged["occupation_title"].fillna(merged["aioe_title"])

    occupation_lookup_final = merged[["soc_code", "occupation_title", "aioe_title", "description"]].drop_duplicates("soc_code")
    occupation_lookup_final.to_csv(OCCUPATION_LOOKUP_FILE, index=False)
    merged.to_csv(TRAINING_FILE, index=False)
    return merged
