import os
import shutil
import logging
from typing import Optional

logger = logging.getLogger(__name__)

def create_directory(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    logger.debug(f"Created directory: {path}")

def create_symlink(source: str, destination: str, overwrite: bool = False) -> None:
    if not os.path.exists(source):
        logger.warning(f"Source path does not exist: {source}")
        raise FileNotFoundError(f"Source file not found: {source}")
        
    source_abs = os.path.abspath(source)
    dest_abs = os.path.abspath(destination)
    
    parent_dir = os.path.dirname(destination)
    create_directory(parent_dir)
    
    if os.path.exists(destination):
        if overwrite:
            try:
                os.remove(destination)
                logger.debug(f"Removed existing file: {dest_abs}")
            except Exception as e:
                logger.error(f"Failed to remove existing file {dest_abs}: {e}")
                raise
        else:
            logger.debug(f"Destination already exists: {dest_abs}")
            return
    
    try:
        os.symlink(source_abs, dest_abs)
        logger.debug(f"Created symlink: {source_abs} -> {dest_abs}")
    except Exception as e:
        if isinstance(e, PermissionError):
            logger.error(f"Permission denied when creating symlink: {dest_abs}")
            logger.error("Make sure you have write permissions to the destination directory")
        else:
            logger.error(f"Failed to create symlink: {e}")
        raise    

def remove_directory(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
        logger.debug(f"Removed directory: {path}")

def get_file_extension(path: str) -> str:
    return os.path.splitext(path)[1]

    