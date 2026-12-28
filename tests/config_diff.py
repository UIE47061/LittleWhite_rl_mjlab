"""Flatten a task configuration to {path: value} so that two can be compared."""

import dataclasses
import re
from typing import Any

# The same part of the robot, named differently in the two models.
RENAMES = (
  (r"\b(FL|FR|RL|RR)_[Ff]oot_(link|collision|site)\b", r"\1_foot"),
  (r"\b(FL|FR|RL|RR)_foot(_collision|_site)?\b", r"\1_foot"),
)


def _name(value: Any) -> str:
  return getattr(value, "__qualname__", type(value).__name__)


def flatten(value: Any, path: str = "") -> dict[str, Any]:
  if dataclasses.is_dataclass(value) and not isinstance(value, type):
    out = {f"{path}": _name(type(value))} if path else {}
    for field in dataclasses.fields(value):
      out |= flatten(getattr(value, field.name), f"{path}/{field.name}")
    return out
  if isinstance(value, dict):
    out = {}
    for key, item in value.items():
      out |= flatten(item, f"{path}/{key}")
    return out
  if isinstance(value, (tuple, list)):
    if value and all(hasattr(item, "name") for item in value):  # sensors
      return flatten({item.name: item for item in value}, path)
    if value and any(dataclasses.is_dataclass(i) or isinstance(i, dict) for i in value):
      return flatten(dict(enumerate(value)), path)
    return {path: tuple(flatten(i, "x").get("x") for i in value)}
  if isinstance(value, slice) or value is None or isinstance(value, (bool, int)):
    return {path: value}
  if isinstance(value, float):
    return {path: float(f"{value:.6g}")}
  if isinstance(value, str):
    for pattern, replacement in RENAMES:
      value = re.sub(pattern, replacement, value)
    return {path: value}
  return {path: _name(value)}
