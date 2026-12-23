"""Validated configuration and fail-stop event loading."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a training or failure configuration is invalid."""


@dataclass(frozen=True)
class TrainConfig:
    model_dim: int
    num_layers: int
    num_heads: int
    batch_size: int
    micro_batch_size: int
    seed: int
    tp: int
    pp: int
    dp: int
    iterations: int
    #: Optional extra ceiling for the TP and DP gates. GPU workers also apply
    #: the hardware safety margin and the workload's per-card limit.
    memory_budget_bytes: int | None = None

    model_family: str = "tiny"
    ffn: int = 0
    groups: int = 0
    kv: int = 0
    vocab: int = 256
    seq: int = 16
    rms_eps: float = 1e-5
    dtype: str = "float32"
    recompute: bool = False
    cache: str = ""
    dropout: float = 0.1
    per_token_loss: bool = False
    scaled_init: bool = True
    config_id: str = ""
    lr_decay_iters: int | None = None
    initial_layer_ranges: list[list[int]] | None = None
    checkpoint_interval: int = 1
    chain: bool = False

    @property
    def world_size(self) -> int:
        return self.tp * self.pp * self.dp


@dataclass(frozen=True)
class FailureEvent:
    after_iteration: int
    failed_rank: int
    other_ranks: tuple[int, ...] = ()
    event_id: int = 0

    @property
    def failed_ranks(self):
        return (self.failed_rank, *self.other_ranks)


@dataclass(frozen=True)
class ChainEvent:
    fault_index: int
    kind: str
    u: float
    offset: float
    target_ranks = None


@dataclass(frozen=True)
class BurstEvent:
    fault_index: int
    kind: str
    target_ranks: list[int]
    offset: float
    u = None


@dataclass(frozen=True)
class LoadedConfig:
    train: TrainConfig
    failures: tuple[FailureEvent, ...] | tuple[ChainEvent | BurstEvent, ...]


_TRAIN_FIELDS = {
    "model_dim",
    "num_layers",
    "num_heads",
    "batch_size",
    "micro_batch_size",
    "seed",
    "tp",
    "pp",
    "dp",
    "iterations",
}
#: Optional training fields: absent or ``null`` is a valid, meaningful value.
_OPTIONAL_TRAIN_FIELDS = {"memory_budget_bytes"}
_EVENT_FIELDS = {"after_iteration", "failed_rank"}


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigError(f"无法读取{label}文件 {path}: {error}") from error
    if not isinstance(value, dict):
        raise ConfigError(f"{label}文件必须是 JSON 对象: {path}")
    return value


def _positive_int(values: dict[str, Any], field: str, label: str) -> int:
    value = values.get(field)
    if type(value) is not int or value <= 0:
        raise ConfigError(f"{label}字段 {field} 必须是正整数")
    return value


def _optional_positive_int(values: dict[str, Any], field: str, label: str) -> int | None:
    """An absent field and an explicit ``null`` both mean "not set"; anything else must
    be a positive integer, so a typo can never be read as "no limit"."""
    if values.get(field) is None:
        return None
    return _positive_int(values, field, label)


def _parse_train(raw: dict[str, Any]) -> TrainConfig:
    missing = _TRAIN_FIELDS - raw.keys()
    if missing:
        raise ConfigError(f"训练配置缺少字段: {sorted(missing)}")
    qwen = raw.get("model_family") == "qwen3"
    extra = {"model_family", "ffn", "groups", "kv", "vocab", "seq", "rms_eps", "dtype",
             "recompute", "cache", "dropout", "per_token_loss", "scaled_init", "config_id"} if qwen else set()
    if extra - raw.keys():
        raise ConfigError(f"missing Qwen3 fields: {sorted(extra - raw.keys())}")
    unknown = raw.keys() - _TRAIN_FIELDS - _OPTIONAL_TRAIN_FIELDS - extra
    if qwen:
        unknown.difference_update(("lr_decay_iters", "initial_layer_ranges", "checkpoint_interval", "chain"))
    if unknown:
        raise ConfigError(f"训练配置包含未知字段: {sorted(unknown)}")
    values = {field: _positive_int(raw, field, "训练配置") for field in _TRAIN_FIELDS}
    values["memory_budget_bytes"] = _optional_positive_int(
        raw, "memory_budget_bytes", "训练配置"
    )
    if qwen:
        values["lr_decay_iters"] = _optional_positive_int(raw, "lr_decay_iters", "Qwen3")
        values["chain"] = raw.get("chain", False)
        if type(values["chain"]) is not bool:
            raise ConfigError("chain must be boolean")
        if values["chain"]:
            if type(raw.get("checkpoint_interval")) is not int or raw["checkpoint_interval"] != 0:
                raise ConfigError("chain requires checkpoint_interval=0")
            values["checkpoint_interval"] = 0
        elif "checkpoint_interval" in raw:
            values["checkpoint_interval"] = _positive_int(raw, "checkpoint_interval", "Qwen3")
        ranges = raw.get("initial_layer_ranges")
        if ranges is not None:
            if not isinstance(ranges, list) or len(ranges) != values["pp"]:
                raise ConfigError("initial_layer_ranges must specify one range per stage")
            cursor = 0
            for pair in ranges:
                if (not isinstance(pair, list) or len(pair) != 2
                        or any(type(i) is not int for i in pair)
                        or pair[0] != cursor or pair[1] <= cursor):
                    raise ConfigError("initial_layer_ranges must be contiguous and nonempty")
                cursor = pair[1]
            if cursor != values["num_layers"]:
                raise ConfigError("initial_layer_ranges must cover the model")
            values["initial_layer_ranges"] = ranges
        if values["micro_batch_size"] != 1:
            raise ConfigError("Qwen3 requires micro_batch_size=1")
        values.update({key: raw[key] for key in extra})
        for key in ("ffn", "groups", "kv", "vocab", "seq"):
            _positive_int(raw, key, "Qwen3")
        if (raw["dtype"] not in ("float32", "bfloat16") or not raw["rms_eps"] > 0
                or raw["kv"] % 2 or raw["num_heads"] % raw["groups"]
                or any(raw[k] % raw["tp"] for k in ("groups", "ffn", "vocab"))
                or raw["tp"] & (raw["tp"] - 1) or not 0 <= raw["dropout"] < 1
                or any(type(raw[k]) is not bool for k in ("scaled_init", "recompute", "per_token_loss"))):
            raise ConfigError("invalid Qwen3 dimensions, dtype or training options")
    if not qwen and values["model_dim"] % values["num_heads"]:
        raise ConfigError("训练配置字段 model_dim 必须能被 num_heads 整除")
    if values["batch_size"] % values["micro_batch_size"]:
        raise ConfigError("训练配置字段 batch_size 必须能被 micro_batch_size 整除")
    return TrainConfig(**values)


def _parse_failures(raw: dict[str, Any], train: TrainConfig) -> tuple[FailureEvent, ...] | tuple[ChainEvent | BurstEvent, ...]:
    if set(raw) != {"events"} or not isinstance(raw.get("events"), list):
        raise ConfigError("故障配置必须只包含 events 数组")
    events = []
    if train.chain:
        if any(isinstance(row, dict) and "target_ranks" in row for row in raw["events"]):
            from .chain_contract import BURST_CASE
            from .chain_contract import events as signed_events

            case = BURST_CASE.get(train.world_size)
            if case is None or raw["events"] != signed_events(case, train.world_size):
                raise ConfigError("burst faults differ from frozen physical targets")
            return tuple(BurstEvent(**row) for row in raw["events"])
        for i, row in enumerate(raw["events"], 1):
            if (not isinstance(row, dict) or set(row) != {"fault_index", "kind", "u", "offset"}
                    or row["fault_index"] != i or row["kind"] not in ("single_gpu", "node_failure")
                    or any(type(row[k]) not in (int, float) or not 0 <= row[k] < 1 for k in ("u", "offset"))):
                raise ConfigError(f"invalid selection stream at event {i}")
            events.append(ChainEvent(**row))
        return tuple(events)
    previous_iteration = 0
    seen_ranks = set()
    qwen = train.model_family == "qwen3"
    fields = {"after_iteration", "failed_ranks", "event_id"} if qwen else _EVENT_FIELDS
    for index, event in enumerate(raw["events"]):
        if not isinstance(event, dict):
            raise ConfigError(f"故障事件 {index} 必须是 JSON 对象")
        unknown = event.keys() - fields
        if unknown:
            field = sorted(unknown)[0]
            raise ConfigError(f"故障事件包含禁止字段: {field}")
        missing = fields - event.keys()
        if missing:
            raise ConfigError(f"故障事件缺少字段: {sorted(missing)}")
        after_iteration = _positive_int(event, "after_iteration", "故障事件")
        ranks = event["failed_ranks"] if qwen else [event["failed_rank"]]
        if not isinstance(ranks, list) or not ranks or any(
                type(r) is not int or not 0 <= r < train.world_size for r in ranks):
            raise ConfigError(f"invalid failed_ranks: {ranks}")
        if len(set(ranks)) != len(ranks) or set(ranks) & seen_ranks:
            raise ConfigError("duplicate failed_rank")
        if after_iteration <= previous_iteration:
            raise ConfigError("after_iteration must increase")
        if qwen and (type(event["event_id"]) is not int or event["event_id"] != index):
            raise ConfigError("event_id must match ordered trace")
        previous_iteration = after_iteration
        seen_ranks.update(ranks)
        events.append(FailureEvent(after_iteration, ranks[0], tuple(ranks[1:]), index))
    return tuple(events)


def load_config(config_path: str | Path, failures_path: str | Path) -> LoadedConfig:
    train = _parse_train(_read_object(Path(config_path), "训练配置"))
    failures = _parse_failures(_read_object(Path(failures_path), "故障配置"), train)
    return LoadedConfig(train=train, failures=failures)
