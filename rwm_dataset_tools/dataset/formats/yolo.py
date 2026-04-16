import os
import yaml
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple, TextIO

from rwm_dataset_tools.dataset.processing import find_relevant_eppo 
from rwm_dataset_tools.utils.path import create_directory, create_symlink
from rwm_dataset_tools.utils.taxonomy import load_hierarchy 

logger = logging.getLogger(__name__)

class YOLOFormatBase:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.output_dir = os.path.expanduser(config['dataset']['output_dir'])
        self.eppo_codes = config['dataset']['eppo_codes'] # This is the TARGET list

        taxonomy_path = config.get('paths', {}).get('taxonomy_file_path', None)
        if taxonomy_path:
            if not os.path.isabs(taxonomy_path):
                 pass 
            self.hierarchy_map = load_hierarchy(taxonomy_path)
        else:
            logger.warning("Taxonomy file path not found in config ('paths.taxonomy_file_path'). Hierarchical lookup disabled.")
            self.hierarchy_map = {}

        self._create_directory_structure()

    def _create_directory_structure(self) -> None:
        structure = self.config['dataset'].get('structure', {})
        self.images_dir = structure.get('images_dir', 'images')
        self.labels_dir = structure.get('labels_dir', 'labels')
        self.train_dir = structure.get('train_dir', 'train')
        self.val_dir = structure.get('val_dir', 'val')
        self.test_dir = structure.get('test_dir', 'test')

        create_directory(self.output_dir)

        self.images_path = os.path.join(self.output_dir, self.images_dir)
        self.train_images_path = os.path.join(self.images_path, self.train_dir)
        self.val_images_path = os.path.join(self.images_path, self.val_dir)
        self.test_images_path = os.path.join(self.images_path, self.test_dir)

        create_directory(self.images_path)
        create_directory(self.train_images_path)
        create_directory(self.val_images_path)
        create_directory(self.test_images_path)

        self.labels_path = os.path.join(self.output_dir, self.labels_dir)
        self.train_labels_path = os.path.join(self.labels_path, self.train_dir)
        self.val_labels_path = os.path.join(self.labels_path, self.val_dir)
        self.test_labels_path = os.path.join(self.labels_path, self.test_dir)

        create_directory(self.labels_path)
        create_directory(self.train_labels_path)
        create_directory(self.val_labels_path)
        create_directory(self.test_labels_path)

    def get_split_paths(self, split: str) -> Tuple[str, str]:
        if split == 'train':
            return self.train_images_path, self.train_labels_path
        elif split == 'val':
            return self.val_images_path, self.val_labels_path
        elif split == 'test':
            return self.test_images_path, self.test_labels_path
        else:
            raise ValueError(f"Invalid split: {split}")

    def create_image_file(self, source_path: str, image_id: int, split: str) -> str:
        images_dir, _ = self.get_split_paths(split)
        _, ext = os.path.splitext(source_path)
        dest_path = os.path.join(images_dir, f"{image_id}{ext}")

        if self.config['dataset'].get('copy_images', False):
            from shutil import copyfile
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            if not os.path.exists(dest_path):
                try:
                    copyfile(source_path, dest_path)
                    logger.debug(f"Copied: {source_path} -> {dest_path}")
                except Exception as e:
                    logger.error(f"Failed to copy file: {e}")
                    raise
        else:
            create_symlink(source_path, dest_path)

        return dest_path

    def row_to_yolo_format(self, row: Dict[str, Any]) -> Optional[str]:
        eppo_code = row['EPPOCode']
        cotyledon_id = row.get('cotyledon') 
        approved_val = row.get('Approved')
        is_approved = False 
        if isinstance(approved_val, bool):
            is_approved = approved_val
        elif isinstance(approved_val, (int, float)):
             is_approved = bool(int(approved_val))

        if pd.isna(eppo_code):
            logger.debug(f"Skipping annotation ID {row.get('Id', 'N/A')} due to missing EPPOCode.")
            return None

        relevant_eppo = find_relevant_eppo(
            eppo_code,
            cotyledon_id,
            is_approved, 
            self.eppo_codes,
            self.hierarchy_map
        )

        if relevant_eppo is None:
            return None

        try:
            class_index = self.eppo_codes.index(relevant_eppo)
        except ValueError:
            logger.error(f"Internal Error: find_relevant_eppo returned '{relevant_eppo}' which is not in the target list {self.eppo_codes}. Skipping annotation.")
            return None

        min_x = row['MinX']
        min_y = row['MinY']
        max_x = row['MaxX']
        max_y = row['MaxY']
        image_width = row['Width']
        image_height = row['Height']

        if pd.isna(min_x) or pd.isna(min_y) or pd.isna(max_x) or pd.isna(max_y) or pd.isna(image_width) or pd.isna(image_height) or image_width <= 0 or image_height <= 0:
             logger.warning(f"Skipping annotation ID {row.get('Id', 'N/A')} for EPPOCode {eppo_code} due to invalid coordinates or image dimensions.")
             return None
        if min_x >= max_x or min_y >= max_y:
             logger.warning(f"Skipping annotation ID {row.get('Id', 'N/A')} for EPPOCode {eppo_code} due to invalid bounding box (min >= max). MinX:{min_x}, MaxX:{max_x}, MinY:{min_y}, MaxY:{max_y}")
             return None

        box_width = max_x - min_x
        box_height = max_y - min_y
        center_x = float(box_width) / 2 + min_x
        center_y = float(box_height) / 2 + min_y

        center_x_norm = center_x / float(image_width)
        center_y_norm = center_y / float(image_height)
        box_width_norm = box_width / float(image_width)
        box_height_norm = box_height / float(image_height)

        center_x_norm = np.clip(center_x_norm, 0.0, 1.0)
        center_y_norm = np.clip(center_y_norm, 0.0, 1.0)
        box_width_norm = np.clip(box_width_norm, 0.0, 1.0)
        box_height_norm = np.clip(box_height_norm, 0.0, 1.0)

        return f"{class_index} {center_x_norm:.6f} {center_y_norm:.6f} {box_width_norm:.6f} {box_height_norm:.6f}"

    def create_label_file(self, annotations: pd.DataFrame, image_id: int, split: str) -> str:
        _, labels_dir = self.get_split_paths(split)
        dest_path = os.path.join(labels_dir, f"{image_id}.txt")

        yolo_lines = []
        for row_tuple in annotations.itertuples(index=False):
            row_dict = row_tuple._asdict()
            yolo_line = self.row_to_yolo_format(row_dict)
            if yolo_line:
                yolo_lines.append(yolo_line)

        with open(dest_path, 'w') as f:
            f.write('\n'.join(yolo_lines))

        return dest_path

    def create_dataset_yaml(self) -> str:
        yaml_filename = self.config['dataset'].get('yaml_filename', 'dataset.yaml')
        yaml_path = os.path.join(self.output_dir, yaml_filename)

        yaml_content = {
            'path': os.path.abspath(self.output_dir), 
            'train': os.path.join(self.images_dir, self.train_dir),
            'val': os.path.join(self.images_dir, self.val_dir),
            'test': os.path.join(self.images_dir, self.test_dir),
            'nc': len(self.eppo_codes),
            'names': self.eppo_codes 
        }

        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)

        return yaml_path