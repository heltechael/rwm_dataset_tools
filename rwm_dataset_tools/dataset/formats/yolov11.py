import os
import logging
from typing import Dict, Any, Optional

from rwm_dataset_tools.dataset.formats.yolo import YOLOFormatBase

logger = logging.getLogger(__name__)

class YOLOv11Format(YOLOFormatBase):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.image_size = config['dataset'].get('image_size', 1280)
        
    def create_dataset_yaml(self) -> str:
        yaml_path = super().create_dataset_yaml()
        logger.info(f"Created YOLOv11 dataset YAML with image size {self.image_size}")
        return yaml_path