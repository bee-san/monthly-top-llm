#!/usr/bin/env python3
"""Monthly whichllm top-model downloader.

Silent when the selected model is unchanged; prints a short status when an
initial download or model change happens. Designed for Hermes no-agent cron.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _ensure_deps() -> None:
    try:
        import huggingface_hub  # noqa: F401
        import whichllm  # noqa: F401
    except Exception:
        if os.environ.get("WHICHLLM_TOP_LLM_IN_UV") == "1":
            raise
        uv = shutil.which("uv") or shutil.which("uvx")
        if not uv:
            raise SystemExit("uv is required to install/run whichllm and huggingface_hub")
        env = os.environ.copy()
        env["WHICHLLM_TOP_LLM_IN_UV"] = "1"
        cmd = [
            "uv",
            "run",
            "--no-project",
            "--with",
            "whichllm",
            "--with",
            "huggingface_hub",
            "python",
            __file__,
            *sys.argv[1:],
        ]
        os.execvpe("uv", cmd, env)


def _safe_name(repo_id: str, filename: str | None = None) -> str:
    raw = repo_id if not filename else f"{repo_id}--{filename}"
    return re.sub(r"[^A-Za-z0-9._-]+", "--", raw).strip("-._")[:180]


def _load_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _truthy(value: str | None) -> bool:
    return bool(value and value.lower() in {"1", "true", "yes", "on"})


def _rank_top_runnable() -> tuple[Any, Any | None, Any]:
    from whichllm.cli import _load_models, _resolve_ranked_gguf_for_run
    from whichllm.engine.ranker import rank_models
    from whichllm.hardware.detector import detect_hardware
    from whichllm.models.benchmark import load_benchmark_cache
    from whichllm.models.grouper import group_models

    context_length = int(os.environ.get("WHICHLLM_CONTEXT_LENGTH", "4096"))
    quant = os.environ.get("WHICHLLM_QUANT") or None
    task_profile = os.environ.get("WHICHLLM_TASK_PROFILE", "general")
    evidence_filter = os.environ.get("WHICHLLM_EVIDENCE_FILTER", "any")
    min_speed_raw = os.environ.get("WHICHLLM_MIN_SPEED_TOK_PER_SEC")
    min_speed = float(min_speed_raw) if min_speed_raw else None
    min_params_raw = os.environ.get("WHICHLLM_MIN_PARAMS_B")
    min_params_b = float(min_params_raw) if min_params_raw else None
    top_n = int(os.environ.get("WHICHLLM_TOP_N", "10"))
    require_direct_top = not _truthy(os.environ.get("WHICHLLM_ALLOW_ESTIMATED_TOP"))

    models = _load_models(refresh=True)
    hardware = detect_hardware()
    if _truthy(os.environ.get("WHICHLLM_CPU_ONLY")):
        hardware.gpus = []

    # Optional selector-only override. Leave unset to ignore swap and use
    # whichllm's detected physical RAM exactly as-is.
    effective_ram_gb = os.environ.get("WHICHLLM_EFFECTIVE_RAM_GB")
    if effective_ram_gb:
        hardware.ram_bytes = int(float(effective_ram_gb) * 1024**3)

    families = group_models(models)
    all_models = []
    for family in families:
        all_models.append(family.base_model)
        all_models.extend(family.variants)

    ranked = rank_models(
        all_models,
        hardware,
        context_length=context_length,
        top_n=top_n,
        quant_filter=quant,
        min_speed=min_speed,
        benchmark_scores=load_benchmark_cache() or {},
        task_profile=task_profile,
        require_direct_top=require_direct_top,
        min_params_b=min_params_b,
        evidence_filter=evidence_filter,
    )
    if not ranked:
        raise RuntimeError("whichllm found no runnable model for this selector profile")

    skipped: list[str] = []
    for item in ranked:
        if item.gguf_variant:
            resolved = _resolve_ranked_gguf_for_run(
                item.model,
                item.gguf_variant,
                all_models,
                quant_filter=quant,
            )
            if resolved:
                return resolved[0], resolved[1], item
            skipped.append(item.model.id)
            continue
        return item.model, None, item

    raise RuntimeError(
        "whichllm recommendations required GGUF builds, but no matching runnable GGUF repo was found; skipped "
        + ", ".join(skipped[:5])
    )


def _download(repo_id: str, filename: str | None, target_dir: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    target_dir.mkdir(parents=True, exist_ok=True)
    if filename:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target_dir),
            token=token,
        )
    else:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
            token=token,
        )


def main() -> int:
    _ensure_deps()

    base_dir = Path(os.environ.get("WHICHLLM_TOP_LLM_DIR", "~/.cache/whichllm-top-llm/models")).expanduser()
    state_path = Path(os.environ.get("WHICHLLM_TOP_LLM_STATE", "~/.local/state/whichllm-top-llm/current.json")).expanduser()

    model, variant, ranked = _rank_top_runnable()
    repo_id = model.id
    filename = getattr(variant, "filename", None) if variant else None
    quant_type = getattr(variant, "quant_type", None) if variant else None
    signature = f"{repo_id}\n{filename or ''}"
    target_dir = base_dir / _safe_name(repo_id, filename)

    old = _load_state(state_path)
    old_signature = old.get("signature") if old else None
    selected_file = target_dir / filename if filename else target_dir

    if old_signature == signature and selected_file.exists():
        return 0

    _download(repo_id, filename, target_dir)

    new_state = {
        "signature": signature,
        "repo_id": repo_id,
        "filename": filename,
        "quant_type": quant_type,
        "ranked_model_id": getattr(getattr(ranked, "model", None), "id", None),
        "quality_score": getattr(ranked, "quality_score", None),
        "estimated_tok_per_sec": getattr(ranked, "estimated_tok_per_sec", None),
        "fit_type": getattr(ranked, "fit_type", None),
        "vram_required_bytes": getattr(ranked, "vram_required_bytes", None),
        "selector_profile": {
            "context_length": int(os.environ.get("WHICHLLM_CONTEXT_LENGTH", "4096")),
            "quant": os.environ.get("WHICHLLM_QUANT") or None,
            "task_profile": os.environ.get("WHICHLLM_TASK_PROFILE", "general"),
            "evidence_filter": os.environ.get("WHICHLLM_EVIDENCE_FILTER", "any"),
            "min_speed_tok_per_sec": os.environ.get("WHICHLLM_MIN_SPEED_TOK_PER_SEC") or None,
            "min_params_b": os.environ.get("WHICHLLM_MIN_PARAMS_B") or None,
            "top_n": int(os.environ.get("WHICHLLM_TOP_N", "10")),
            "allow_estimated_top": _truthy(os.environ.get("WHICHLLM_ALLOW_ESTIMATED_TOP")),
            "effective_ram_gb": os.environ.get("WHICHLLM_EFFECTIVE_RAM_GB") or None,
        },
        "target_dir": str(target_dir),
    }
    _atomic_write_json(state_path, new_state)

    removed = None
    if old and old.get("target_dir") and old.get("target_dir") != str(target_dir):
        old_dir = Path(old["target_dir"]).expanduser()
        try:
            if old_dir.is_dir() and base_dir in old_dir.parents:
                shutil.rmtree(old_dir)
                removed = str(old_dir)
        except Exception as exc:
            removed = f"failed to remove {old_dir}: {exc}"

    if old_signature:
        print(f"whichllm top model changed; downloaded {repo_id}" + (f"/{filename}" if filename else ""))
        if removed:
            print(f"old download cleanup: {removed}")
    else:
        print(f"whichllm top model downloaded: {repo_id}" + (f"/{filename}" if filename else ""))
    print(f"stored in: {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
