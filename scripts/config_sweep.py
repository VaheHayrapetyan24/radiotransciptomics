#!/usr/bin/env python3
"""Run a Cartesian sweep over config values and train once per combination.

Examples:
  uv run python -m scripts.config_sweep \
    --base-config configs/config.yaml \
    --set training.batch_size=8,16,32 \
    --set training.learning_rate=1e-5,5e-5,1e-4 \
    --set model.d_model=128,256 \
    --range training.epochs=50:150:50

  # dry run only (prints commands without executing them)
  uv run python -m scripts.config_sweep --dry-run \
    --set training.batch_size=8,16 \
    --set training.learning_rate=1e-5,5e-5

  # resume an interrupted sweep at combination 86
  uv run python -m scripts.config_sweep --start-at 86 --set ...

The script writes a YAML file for each configuration combination to sweep_configs/, then
calls (from the repository root):
  uv run train.py --config <generated-config>

Each training run keeps the standard outputs/run_<timestamp> layout automatically.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import itertools
import re
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUE_WORDS = {"1", "true", "yes", "on"}
ALL_ON_WORDS = {"all_on", "all-on", "all_on_true", "all_true", "all"}
ALL_OFF_WORDS = {"all_off", "all-off", "all_off_false", "all_false", "none"}


def normalize_path(path: str) -> str:
    return path.strip()


def parse_scalar(value: str):
    text = value.strip()
    if not text:
        return ""
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", text):
        return float(text)
    if (text.startswith("'") and text.endswith("'")) or (text.startswith('"') and text.endswith('"')):
        return yaml.safe_load(text)
    return text


def _all_known_paths(cfg: dict, prefix: str = "") -> list[str]:
    paths: list[str] = []
    if not isinstance(cfg, dict):
        return paths
    for key, value in cfg.items():
        path = f"{prefix}.{key}" if prefix else key
        paths.append(path)
        if isinstance(value, dict):
            paths.extend(_all_known_paths(value, path))
    return paths


def set_nested_value(cfg: dict, dotted_path: str, value):
    dotted_path = normalize_path(dotted_path)
    if not dotted_path:
        raise ValueError("Config path cannot be empty.")

    known_paths = _all_known_paths(cfg)
    if dotted_path not in known_paths:
        suggestion = difflib.get_close_matches(dotted_path, known_paths, n=1)
        if suggestion:
            raise ValueError(
                f"Unknown config path '{dotted_path}'. Did you mean '{suggestion[0]}'?"
            )
        raise ValueError(
            f"Unknown config path '{dotted_path}'. "
            "Only existing config keys may be overridden."
        )

    parts = dotted_path.split(".")
    section = cfg
    for part in parts[:-1]:
        if part not in section or not isinstance(section[part], dict):
            section[part] = {}
        section = section[part]

    if dotted_path == "tokenizer.feature_groups" and isinstance(value, dict):
        groups = section.get("feature_groups", [])
        if not isinstance(groups, list):
            groups = []

        # Explicitly set all groups to False first so the generated configs always
        # include enabled: false for any feature group not turned on.
        for group in groups:
            if isinstance(group, dict):
                group["enabled"] = False

        by_name = {g.get("name"): g for g in groups if isinstance(g, dict) and "name" in g}

        if "all" in value:
            enabled = bool(value["all"])
            for group in groups:
                if isinstance(group, dict):
                    group["enabled"] = enabled

        for name, enabled in value.items():
            if name == "all":
                continue
            if name in by_name:
                by_name[name]["enabled"] = bool(enabled)
            else:
                groups.append({"name": name, "enabled": bool(enabled), "keywords": []})
        section["feature_groups"] = groups
        return

    section[parts[-1]] = value


def parse_group_values(raw: str):
    segments = [seg.strip() for seg in raw.split(";") if seg.strip()]
    if not segments:
        return []

    # Special form: each semicolon-delimited segment is one feature-group dimension,
    # e.g. clinical_demographics:off,on;clinical_pathology:off,on
    # This generates the full Cartesian product across those group toggles.
    group_dim_specs = []
    for segment in segments:
        if ":" not in segment and "=" not in segment:
            continue
        if ":" in segment:
            name, value_str = [p.strip() for p in segment.split(":", 1)]
        elif "=" in segment:
            name, value_str = [p.strip() for p in segment.split("=", 1)]
        else:
            continue
        if not name:
            continue
        values = [v.strip() for v in value_str.split(",") if v.strip()]
        if not values:
            continue
        group_dim_specs.append((name, [v.lower() in TRUE_WORDS for v in values]))

    if group_dim_specs:
        # If every segment looks like a single dimension, do Cartesian product over them.
        product_states = [{}]
        for name, bool_values in group_dim_specs:
            next_states = []
            for state in product_states:
                for enabled in bool_values:
                    merged = dict(state)
                    merged[name] = enabled
                    next_states.append(merged)
            product_states = next_states
        return product_states

    # Legacy / fallback behavior: one or more presets as individual dicts.
    states = []
    for segment in segments:
        items = [p.strip() for p in segment.split(",") if p.strip()]
        if not items:
            continue

        lowered_items = [item.lower() for item in items]
        if any(item in ALL_ON_WORDS for item in lowered_items) and any(
                item in ALL_OFF_WORDS for item in lowered_items):
            states.append({"all": True})
            states.append({"all": False})
            continue

        if all((":" in item or "=" in item) for item in items):
            group_map = {}
            for item in items:
                name, value = [part.strip() for part in re.split("[:=]", item, maxsplit=1)]
                group_map[name] = value.lower() in TRUE_WORDS
            states.append(group_map)
            continue

        if all(item in ALL_ON_WORDS | ALL_OFF_WORDS for item in lowered_items):
            states.extend({"all": item in ALL_ON_WORDS} for item in lowered_items)
            continue

        group_map = {}
        for item in items:
            if item.lower() in ALL_ON_WORDS:
                group_map["all"] = True
            elif item.lower() in ALL_OFF_WORDS:
                group_map["all"] = False
            elif ":" in item or "=" in item:
                name, value = [part.strip() for part in re.split("[:=]", item, maxsplit=1)]
                group_map[name] = value.lower() in TRUE_WORDS
            else:
                group_map[item] = True
        states.append(group_map)

    return states


def parse_value_list(raw: str, path: str | None = None):
    if raw is None:
        return []
    if path and path.endswith("feature_groups"):
        return parse_group_values(raw)
    return [parse_scalar(v.strip()) for v in raw.split(",") if v.strip()]


def parse_range(raw: str):
    pieces = [p.strip() for p in raw.split(":")]
    if len(pieces) == 2:
        start, stop = pieces
        return [parse_scalar(start), parse_scalar(stop)]
    if len(pieces) == 3:
        start, stop, step = pieces
        return [parse_scalar(start), parse_scalar(stop), parse_scalar(step)]
    raise ValueError(f"Range format must be START:STOP or START:STOP:STEP; got: {raw}")


def fmt_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, dict):
        items = []
        for key, val in value.items():
            items.append(f"{key}:{'on' if bool(val) else 'off'}")
        return "{" + ",".join(items) + "}"
    return str(value)


def normalize_key(key: str) -> str:
    return key.replace(".", "_").replace("/", "_")


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def dump_yaml(path: Path, cfg: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def build_specs(args):
    specs = []
    for item in args.set or []:
        if "=" not in item:
            raise ValueError(f"--set must be in PATH=VALUE1,VALUE2 form; got: {item}")
        key, value_str = item.split("=", 1)
        key = normalize_path(key.strip())
        specs.append({"type": "list", "path": key, "values": parse_value_list(value_str, key)})

    for item in args.range or []:
        if "=" not in item:
            raise ValueError(f"--range must be in PATH=START:STOP[:STEP] form; got: {item}")
        key, value_str = item.split("=", 1)
        key = normalize_path(key.strip())
        start, stop, *rest = parse_range(value_str)
        step = rest[0] if rest else 1

        if isinstance(start, (int, float)) and isinstance(stop, (int, float)):
            if abs(float(step)) == 0:
                raise ValueError(f"Range step cannot be zero for {key}: {value_str}")
            sequence = []
            current = float(start)
            end = float(stop)
            step_val = float(step)
            if step_val > 0:
                while current <= end + 1e-12:
                    sequence.append(current)
                    current += step_val
            else:
                while current >= end - 1e-12:
                    sequence.append(current)
                    current += step_val
            values = [parse_scalar(str(v)) for v in sequence]
        else:
            raise ValueError(f"Range values must be numeric for {key}: {value_str}")

        specs.append({"type": "list", "path": key, "values": values})

    if not specs:
        raise ValueError("No sweep values supplied. Use --set or --range at least once.")

    # Keep the declared order intact while building the Cartesian product.
    return specs


def run_single_combo(base_cfg: dict, combo: list[tuple[str, object]], dry_run: bool,
                     log_to_file: bool = False, detached: bool = False):
    cfg = copy.deepcopy(base_cfg)
    for path, value in combo:
        set_nested_value(cfg, path, value)

    sweep_dir = REPO_ROOT / "sweep_configs"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    label = "_".join(f"{normalize_key(path)}={fmt_value(value)}" for path, value in combo)
    label = re.sub(r"[^A-Za-z0-9_.=\-]+", "_", label)
    label = label[:180]

    config_path = sweep_dir / f"{label}.yaml"
    dump_yaml(config_path, cfg)

    log_path = sweep_dir / f"{label}.log" if log_to_file else None
    if dry_run:
        print(f"[dry-run] uv run train.py --config {config_path}")
        if log_path:
            print(f"[dry-run] log: {log_path}")
        return config_path

    print(f"\n=== Running sweep: {label} ===")
    cmd = ["uv", "run", "train.py", "--config", str(config_path)]
    print(f"CMD: {' '.join(cmd)}")

    if log_path:
        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write(f"Command: {' '.join(cmd)}\n\n")

    if detached:
        with open(log_path, "a", encoding="utf-8") if log_path else nullcontext() as log_file:
            if log_path:
                log_file.write("\n[started detached]\n")
            output = log_file if log_path else subprocess.DEVNULL
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=output, stderr=output, text=True)
            print(f"[detached] pid={proc.pid} log={log_path or 'discarded'}")
            return config_path

    if log_path:
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write("\n[run started]\n")
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=log_file, stderr=log_file,
                                  check=False, text=True)
    else:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)

    if proc.returncode != 0:
        print(f"Running command failed for {label} (exit code {proc.returncode})")
        if log_path:
            print(f"See logs: {log_path}")
        return config_path

    if log_path:
        print(f"Completed: {label} | log: {log_path}")
    return config_path


def expand_cli_overrides(argv):
    normalized = []
    bool_flags = {"--log", "--detached", "--dry-run", "--help"}
    own_options = ("--set", "--range", "--base-config", "--start-at")
    i = 0
    while i < len(argv):
        token = argv[i]
        if token.startswith("--") and token not in bool_flags and not token.startswith(own_options):
            if "=" in token:
                key, value = token[2:].split("=", 1)
                normalized.append("--set")
                normalized.append(f"{key}={value}")
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                key = token[2:]
                normalized.append("--set")
                normalized.append(f"{key}={argv[i + 1]}")
                i += 1
            else:
                normalized.append(token)
        else:
            normalized.append(token)
        i += 1
    return normalized


def main():
    parser = argparse.ArgumentParser(description="Sweep config values by Cartesian product and run training for each combination.")
    parser.add_argument("--base-config", default="configs/config.yaml",
                        help="Base YAML config to modify (relative to the repository root).")
    parser.add_argument("--set", action="append", default=[], help="Key/value sweep, e.g. training.batch_size=8,16,32")
    parser.add_argument("--range", action="append", default=[], help="Numeric range sweep, e.g. training.learning_rate=1e-5:5e-5:1e-5")
    parser.add_argument("--start-at", type=int, default=1,
                        help="1-based index of the first combination to run (resume a sweep).")
    parser.add_argument("--dry-run", action="store_true", help="Print the generated commands without running training.")
    parser.add_argument("--log", action="store_true", help="Write each run's stdout/stderr to a .log file beside the generated YAML config.")
    parser.add_argument("--detached", action="store_true", help="Start each training run in the background without streaming its logs to the terminal.")
    argv = expand_cli_overrides(sys.argv[1:])
    args = parser.parse_args(argv)

    base_config = REPO_ROOT / args.base_config
    if not base_config.exists():
        raise FileNotFoundError(f"Base config not found: {base_config}")

    base_cfg = load_yaml(base_config)
    specs = build_specs(args)

    value_lists = []
    for spec in specs:
        values = spec["values"]
        if not values:
            raise ValueError(f"No values supplied for {spec['path']}")
        value_lists.append((spec["path"], values))

    combos = list(itertools.product(*[values for _, values in value_lists]))
    if not combos:
        raise ValueError("Sweep produced no combos")

    print(f"Base config: {base_config}")
    print(f"Sweep properties: {[path for path, _ in value_lists]}")
    print(f"Total combinations: {len(combos)}")

    if args.detached and not args.log:
        print("[note] --detached without --log will suppress terminal output and keep the training logs in the terminal's detached stream.")

    for idx, combo in enumerate(combos, start=1):
        if idx < args.start_at:
            continue
        current = list(zip([path for path, _ in value_lists], combo))
        print(f"\nProgress: {idx}/{len(combos)} | {', '.join(f'{path}={fmt_value(value)}' for path, value in current)}")
        run_single_combo(
            base_cfg,
            current,
            dry_run=args.dry_run,
            log_to_file=args.log,
            detached=args.detached,
        )

    print("\nSweep finished.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI failure path
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
