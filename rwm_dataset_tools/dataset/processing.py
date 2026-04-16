import os
import json
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

def partition_by_image_id(data: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    return {img_id: group for img_id, group in data.groupby('ImageId')}

def process_psez_annotations(data: pd.DataFrame, psez_crops: List[str]) -> pd.DataFrame:
    logger.info("Processing PSEZ annotations...")

    psez_data = data[data['EPPOCode'] == 'PSEZ'].copy()
    non_psez_data = data[data['EPPOCode'] != 'PSEZ'].copy()

    logger.info(f"Found {len(psez_data)} PSEZ annotations")

    valid_psez_indices = []

    for idx, psez_row in psez_data.iterrows():
        image_id = psez_row['ImageId']

        # check if there's a crop box in the same image that encloses this PSEZ
        crop_boxes = non_psez_data[
            (non_psez_data['ImageId'] == image_id) &
            (non_psez_data['EPPOCode'].isin(psez_crops))
        ]

        for _, crop_row in crop_boxes.iterrows():
            # check if the center of PSEZ is inside the crop box
            if center_enclosed(
                inner_box=np.array([
                    psez_row['MinX'], psez_row['MinY'],
                    psez_row['MaxX'], psez_row['MaxY']
                ]),
                outer_box=np.array([
                    crop_row['MinX'], crop_row['MinY'],
                    crop_row['MaxX'], crop_row['MaxY']
                ])
            ):
                # PSEZ is inside a crop box
                valid_psez_indices.append(idx)
                logger.debug(f"PSEZ {psez_row['Id']} is enclosed by crop {crop_row['Id']} ({crop_row['EPPOCode']})")
                break

    valid_psez_data = psez_data.loc[valid_psez_indices]

    logger.info(f"Found {len(valid_psez_data)} valid PSEZ annotations inside crop boxes")
    logger.info(f"Filtered out {len(psez_data) - len(valid_psez_data)} PSEZ annotations")

    result = pd.concat([non_psez_data, valid_psez_data])

    return result

def center_enclosed(inner_box: np.ndarray, outer_box: np.ndarray) -> bool:
    width = inner_box[2] - inner_box[0]
    center_x = inner_box[0] + width/2.0

    height = inner_box[3] - inner_box[1]
    center_y = inner_box[1] + height/2.0

    return (
        center_x > outer_box[0] and  # x1
        center_y > outer_box[1] and  # y1
        center_x < outer_box[2] and  # x2
        center_y < outer_box[3]      # y2
    )

def find_relevant_eppo(
    eppo_code: str,
    cotyledon_id: Optional[int], # allow None just in case
    is_approved: bool, 
    target_eppo_codes: List[str],
    hierarchy_map: Dict[str, str],
    max_depth: int = 10
) -> Optional[str]:
    if pd.isna(eppo_code):
        return None

    current_eppo = str(eppo_code).strip()

    if not is_approved:
        logger.debug(f"Annotation unapproved ('{current_eppo}'). Skipping hierarchy, attempting Cotyledon Fallback.")
        # directly attempt cotyledon fFallback for unapproved annotations
        if cotyledon_id == -100 and 'PPPMM' in target_eppo_codes:
            logger.debug(f"Unapproved Fallback: Cotyledon ID -100 maps to target 'PPPMM'.")
            return 'PPPMM'
        if cotyledon_id == -101 and 'PPPDD' in target_eppo_codes:
            logger.debug(f"Unapproved Fallback: Cotyledon ID -101 maps to target 'PPPDD'.")
            return 'PPPDD'
        # if fallback doesn't apply (e.g., PPPMM/PPPDD not targets, or different cotyledon_id)
        logger.debug(f"Unapproved Fallback failed for '{current_eppo}' (Cotyledon: {cotyledon_id}). Skipping.")
        return None

    # IF THUMBNAIL IS APPROVED
    # 1. Direct Match
    if current_eppo in target_eppo_codes:
        return current_eppo

    # 2. Prefix Match
    for target_code in target_eppo_codes:
        if current_eppo.startswith(target_code):
             logger.debug(f"Approved Prefix match: '{current_eppo}' starts with target '{target_code}'. Using '{target_code}'.")
             return target_code

    # 3. Hierarchical Search
    visited = {current_eppo}
    temp_eppo = current_eppo
    for _ in range(max_depth):
        parent_eppo = hierarchy_map.get(temp_eppo)

        if parent_eppo is None:
            logger.debug(f"Approved Hierarchy traversal stopped for '{eppo_code}': No parent found for '{temp_eppo}'.")
            break

        parent_eppo = parent_eppo.strip()

        if parent_eppo in target_eppo_codes:
            logger.debug(f"Approved Hierarchy match: '{eppo_code}' -> ... -> '{parent_eppo}' (target). Using '{parent_eppo}'.")
            return parent_eppo

        if parent_eppo in visited:
             logger.warning(f"Cycle detected in hierarchy traversal for '{eppo_code}' at '{parent_eppo}'. Stopping search.")
             break

        visited.add(parent_eppo)
        temp_eppo = parent_eppo 

    if _ == max_depth -1:
         logger.warning(f"Hierarchy traversal for approved '{eppo_code}' reached max depth ({max_depth}) without finding a target match.")

    # 4. Cotyledon Fallback (Only reached if Approved and steps 1-3 failed)
    if cotyledon_id == -100 and 'PPPMM' in target_eppo_codes:
        logger.debug(f"Approved Fallback: Direct/Hierarchy failed for '{eppo_code}', Cotyledon ID -100 maps to target 'PPPMM'.")
        return 'PPPMM'
    if cotyledon_id == -101 and 'PPPDD' in target_eppo_codes:
        logger.debug(f"Approved Fallback: Direct/Hierarchy failed for '{eppo_code}', Cotyledon ID -101 maps to target 'PPPDD'.")
        return 'PPPDD'

    # 5. No Match Found (For approved annotations after all checks)
    logger.debug(f"No relevant target EPPO code found for approved '{eppo_code}' after all checks.")
    return None

def determine_dataset_split(
    data_rows: pd.DataFrame,
    config: Dict[str, Any],
    rng: np.random.RandomState = None
) -> str:
    if rng is None:
        rng = np.random.RandomState()

    row = data_rows.iloc[0]
    upload_id = row['UploadId']
    image_id = row['ImageId']
    grown_weed = row['GrownWeed']

    fixed_sets = config['dataset']['fixed_sets']
    if upload_id in fixed_sets['train_uploads']:
        return 'train'
    elif upload_id in fixed_sets['val_uploads']:
        return 'val'
    elif upload_id in fixed_sets['test_uploads']:
        return 'test'

    if image_id in fixed_sets['train_images']:
        return 'train'
    elif image_id in fixed_sets['val_images']:
        return 'val'
    elif image_id in fixed_sets['test_images']:
        return 'test'

    #if grown_weed:
        #return 'train'

    split_probs = config['dataset']['split_probabilities']
    probabilities = np.array([
        split_probs['train'],
        split_probs['val'],
        split_probs['test']
    ])

    # Normalize probs
    probabilities = probabilities / probabilities.sum()

    split_idx = rng.choice(3, p=probabilities)
    return ['train', 'val', 'test'][split_idx]

def parse_poly_data(poly_data_str: str) -> List[Dict[str, Any]]:
    if pd.isna(poly_data_str):
        return []

    try:
        return json.loads(poly_data_str)
    except (json.JSONDecodeError, TypeError):
        logger.warning(f"Failed to parse PolyData: {poly_data_str}")
        return []