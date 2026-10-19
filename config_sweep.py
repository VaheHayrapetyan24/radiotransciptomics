#!/usr/bin/env python3
"""Run a Cartesian sweep over config values and train once per combination.

Examples:
  python config_sweep.py \
    --base-config configs/config.yaml \
    --set training.batch_size=8,16,32 \
    --set training.learning_rate=1e-5,5e-5,1e-4 \
    --set model.d_model=128,256 \
    --range training.epochs=50:150:50

  # dry run only (prints commands without executing them)
  python config_sweep.py --dry-run \
    --set training.batch_size=8,16 \
    --set training.learning_rate=1e-5,5e-5

The script writes a temporary YAML file for each configuration combination, then calls:
  uv run train.py --config <temp-config>

Each training run keeps the standard outputs/run_<timestamp> layout automatically.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import itertools
import os
import re
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import yaml


def normalize_path(path: str) -> str:
    return path.strip()


def parse_scalar(value: str):
    s = value.strip()
    if not s:
        return ""
    lowered = s.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", s):
        return float(s)
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        return yaml.safe_load(s)
    return s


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
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]

    if dotted_path == "tokenizer.feature_groups" and isinstance(value, dict):
        groups = cur.get("feature_groups", [])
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
        cur["feature_groups"] = groups
        return

    cur[parts[-1]] = value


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
        group_dim_specs.append((name, [v.lower() in {"1", "true", "yes", "on"} for v in values]))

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

        if any(item.lower() in {"all_on", "all-on", "all_on_true", "all_true", "all"} for item in items) and any(
            item.lower() in {"all_off", "all-off", "all_off_false", "all_false", "none"} for item in items
        ):
            states.append({"all": True})
            states.append({"all": False})
            continue

        if all((":" in item or "=" in item) for item in items):
            group_map = {}
            for item in items:
                if ":" in item:
                    name, value = [p.strip() for p in item.split(":", 1)]
                    group_map[name] = value.lower() in {"1", "true", "yes", "on"}
                elif "=" in item:
                    name, value = [p.strip() for p in item.split("=", 1)]
                    group_map[name] = value.lower() in {"1", "true", "yes", "on"}
            states.append(group_map)
            continue

        if all(item.lower() in {"all_on", "all-on", "all_on_true", "all_true", "all", "all_off", "all-off", "all_off_false", "all_false", "none"} for item in items):
            for item in items:
                if item.lower() in {"all_on", "all-on", "all_on_true", "all_true", "all"}:
                    states.append({"all": True})
                elif item.lower() in {"all_off", "all-off", "all_off_false", "all_false", "none"}:
                    states.append({"all": False})
            continue

        group_map = {}
        for item in items:
            if item.lower() in {"all_on", "all-on", "all_on_true", "all_true", "all"}:
                group_map["all"] = True
                continue
            if item.lower() in {"all_off", "all-off", "all_off_false", "all_false", "none"}:
                group_map["all"] = False
                continue
            if ":" in item:
                name, value = [p.strip() for p in item.split(":", 1)]
                group_map[name] = value.lower() in {"1", "true", "yes", "on"}
            elif "=" in item:
                name, value = [p.strip() for p in item.split("=", 1)]
                group_map[name] = value.lower() in {"1", "true", "yes", "on"}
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


def generate_sequence(start, stop, step=None):
    if step is None:
        step = 1
    step = float(step)

    values = []
    current = start
    while True:
        values.append(current)
        if step > 0 and current >= stop:
            break
        if step < 0 and current <= stop:
            break
        next_value = current + step
        if step > 0 and next_value > stop and current != stop:
            break
        if step < 0 and next_value < stop and current != stop:
            break
        current = next_value
    return values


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


def run_single_combo(base_cfg: dict, combo: list[tuple[str, object]], repo_root: Path, dry_run: bool, log_to_file: bool = False, detached: bool = False):
    cfg = copy.deepcopy(base_cfg)
    for path, value in combo:
        set_nested_value(cfg, path, value)

    sweep_dir = repo_root / "sweep_configs"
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
        stdout_target = subprocess.DEVNULL if log_path is None else str(log_path)
        stderr_target = subprocess.DEVNULL if log_path is None else str(log_path)
        with open(log_path, "a", encoding="utf-8") if log_path else nullcontext() as log_file:
            if log_path:
                log_file.write("\n[started detached]\n")
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                stdout=log_file if log_path else stdout_target,
                stderr=log_file if log_path else stderr_target,
                text=True,
            )
            print(f"[detached] pid={proc.pid} log={log_path or 'terminal'}")
            return config_path

    if log_path:
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n[run started]\n")
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                stdout=log_file,
                stderr=log_file,
                check=False,
                text=True,
            )
    else:
        proc = subprocess.run(cmd, cwd=str(repo_root), check=False)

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
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--") and tok not in bool_flags and not tok.startswith("--set") and not tok.startswith("--range") and not tok.startswith("--base-config"):
            if "=" in tok:
                key, value = tok[2:].split("=", 1)
                normalized.append("--set")
                normalized.append(f"{key}={value}")
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                key = tok[2:]
                normalized.append("--set")
                normalized.append(f"{key}={argv[i + 1]}")
                i += 1
            else:
                normalized.append(tok)
        else:
            normalized.append(tok)
        i += 1
    return normalized


def main():
    parser = argparse.ArgumentParser(description="Sweep config values by Cartesian product and run training for each combination.")
    parser.add_argument("--base-config", default="configs/config.yaml", help="Base YAML config to modify.")
    parser.add_argument("--set", action="append", default=[], help="Key/value sweep, e.g. training.batch_size=8,16,32")
    parser.add_argument("--range", action="append", default=[], help="Numeric range sweep, e.g. training.learning_rate=1e-5:5e-5:1e-5")
    parser.add_argument("--dry-run", action="store_true", help="Print the generated commands without running training.")
    parser.add_argument("--log", action="store_true", help="Write each run's stdout/stderr to a .log file beside the generated YAML config.")
    parser.add_argument("--detached", action="store_true", help="Start each training run in the background without streaming its logs to the terminal.")
    argv = expand_cli_overrides(sys.argv[1:])
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent
    base_config = repo_root / args.base_config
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
        if idx < 86: continue;
        current = list(zip([path for path, _ in value_lists], combo))
        print(f"\nProgress: {idx}/{len(combos)} | {', '.join(f'{path}={fmt_value(value)}' for path, value in current)}")
        run_single_combo(
            base_cfg,
            current,
            repo_root,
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
