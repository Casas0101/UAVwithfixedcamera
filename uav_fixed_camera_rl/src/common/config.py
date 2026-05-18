"""Configuration loading and management."""

import copy
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


def _deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge overrides into base, returning a new dict."""
    merged = base.copy()
    for key, value in overrides.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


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
        return copy.deepcopy(object.__getattribute__(self, "_data"))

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
        if name not in self._data:
            raise AttributeError(f"Config has no section '{name}'")
        data = self._data[name]
        if isinstance(data, dict):
            return ConfigDict(data)
        return data

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def override(self, overrides: Dict[str, Any]) -> "Config":
        """Return a new Config with applied overrides (deep/recursive merge)."""
        c = Config.__new__(Config)
        c._config_path = self._config_path
        c._data = _deep_merge(self._data, overrides)
        return c

    def __repr__(self) -> str:
        return f"Config({self._config_path})"


def load_config(config_path: Union[str, Path]) -> Config:
    """Load a Config from a YAML file path."""
    return Config(config_path)
