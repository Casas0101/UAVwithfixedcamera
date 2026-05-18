"""Configuration loading and management."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


class ConfigDict:
    """Dictionary wrapper providing attribute-style access.

    Nested dicts are recursively wrapped as ConfigDict instances.
    """

    def __init__(self, data: Dict[str, Any]):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        data: Dict[str, Any] = object.__getattribute__(self, "_data")
        if name not in data:
            raise AttributeError(f"Config dict has no key '{name}'")
        value = data[name]
        if isinstance(value, dict):
            return ConfigDict(value)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        object.__getattribute__(self, "_data")[name] = value

    def __contains__(self, name: str) -> bool:
        return name in object.__getattribute__(self, "_data")

    def get(self, key: str, default: Any = None) -> Any:
        val = object.__getattribute__(self, "_data").get(key, default)
        if isinstance(val, dict):
            return ConfigDict(val)
        return val

    def to_dict(self) -> Dict[str, Any]:
        return object.__getattribute__(self, "_data").copy()

    def __repr__(self) -> str:
        return f"ConfigDict({object.__getattribute__(self, '_data')})"


class Config:
    """Main configuration class.

    Loads a YAML file and provides top-level access as attributes.
    Each section (e.g. ``config.quadrotor``) is a ConfigDict.

    Usage::

        cfg = Config("config/base.yaml")
        print(cfg.quadrotor.mass)   # 1.0
        print(cfg.rl.algorithm)     # "sac"
    """

    def __init__(self, config_path: Union[str, Path]):
        self._config_path = Path(config_path)
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        with open(self._config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        data = self._data.get(name)
        if data is None:
            raise AttributeError(f"Config has no section '{name}'")
        if isinstance(data, dict):
            return ConfigDict(data)
        return data

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return self._data.copy()

    def override(self, overrides: Dict[str, Any]) -> "Config":
        """Return a new Config with applied overrides (shallow merge)."""
        merged = self._data.copy()
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        c = Config.__new__(Config)
        c._config_path = self._config_path
        c._data = merged
        return c

    def __repr__(self) -> str:
        return f"Config({self._config_path})"


def load_config(config_path: Union[str, Path]) -> Config:
    """Load a Config from a YAML file path."""
    return Config(config_path)
