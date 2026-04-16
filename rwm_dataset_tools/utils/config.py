import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_ENV_DB_KEYS: Dict[str, str] = {
    'server': 'RWM_DB_SERVER',
    'name': 'RWM_DB_NAME',
    'user': 'RWM_DB_USER',
    'password': 'RWM_DB_PASSWORD',
    'driver': 'RWM_DB_DRIVER',
}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv_file() -> None:
    env_path = _PROJECT_ROOT / '.env'
    if env_path.exists():
        load_dotenv(env_path, override=False)
        logger.debug(f"Loaded environment variables from {env_path}")
    else:
        logger.debug(f"No .env file found at {env_path}; relying on process environment")


def _build_database_config() -> Dict[str, str]:
    _load_dotenv_file()
    missing = [env_var for env_var in _ENV_DB_KEYS.values() if not os.environ.get(env_var)]
    if missing:
        raise RuntimeError(
            "Missing required database environment variables: "
            f"{', '.join(missing)}. Create a `.env` file in the project root "
            "(see `.env.example`) or export the variables in your shell."
        )
    return {config_key: os.environ[env_var] for config_key, env_var in _ENV_DB_KEYS.items()}


def _load_yaml_config(config_path: str) -> Dict[str, Any]:
    logger.info(f"Loading configuration from {config_path}")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if 'inherit' in config:
        inherit_path = config['inherit']

        if not os.path.isabs(inherit_path):
            config_dir = os.path.dirname(config_path)
            inherit_path = os.path.join(config_dir, inherit_path)

        inherited_config = _load_yaml_config(inherit_path)

        del config['inherit']

        return merge_configs(inherited_config, config)

    return config


def load_config(config_path: str) -> Dict[str, Any]:
    config = _load_yaml_config(config_path)
    config['database'] = _build_database_config()
    return config


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    result = base_config.copy()

    for key, value in override_config.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value

    return result
