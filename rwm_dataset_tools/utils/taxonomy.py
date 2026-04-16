import pandas as pd
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

def load_hierarchy(csv_path: str) -> Dict[str, str]:

    child_to_parent_eppo = {}
    try:
        logger.info(f"Loading taxonomy hierarchy from: {csv_path}")
        df = pd.read_csv(csv_path)

        required_cols = ['EppoCode', 'Parent', 'PlantId']
        if not all(col in df.columns for col in required_cols):
            logger.error(f"CSV file {csv_path} must contain columns: {required_cols}")
            return {}

        plant_id_to_eppo = df.drop_duplicates(subset=['PlantId']).set_index('PlantId')['EppoCode'].to_dict()
        logger.info(f"Created PlantId -> EppoCode map with {len(plant_id_to_eppo)} entries.")

        # create child EPPO -> parent EPPO mapping
        processed_count = 0
        for _, row in df.iterrows():
            child_eppo = row['EppoCode']
            parent_id = row['Parent']

            # check if parent_id is a valid key in our map
            if pd.notna(parent_id) and int(parent_id) in plant_id_to_eppo:
                parent_eppo = plant_id_to_eppo[int(parent_id)]
                # store mapping only if parent is different from child
                if child_eppo != parent_eppo:
                    child_to_parent_eppo[child_eppo] = parent_eppo
                    processed_count += 1
            elif pd.isna(parent_id):
                logger.debug(f"EppoCode {child_eppo} has no parent ID (NaN).")
            else:
                 logger.warning(f"Could not find parent EPPO code for ParentId {parent_id} (Child: {child_eppo}). ParentId might be missing from PlantId column.")


        logger.info(f"Successfully built child->parent hierarchy map with {len(child_to_parent_eppo)} entries.")

        example_keys = list(child_to_parent_eppo.keys())[:5]
        for key in example_keys:
            logger.debug(f"Hierarchy example: {key} -> {child_to_parent_eppo[key]}")


    except FileNotFoundError:
        logger.error(f"Taxonomy hierarchy file not found: {csv_path}")
        return {}
    except Exception as e:
        logger.error(f"Failed to load or process taxonomy hierarchy from {csv_path}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {}

    return child_to_parent_eppo