<div align="center">

# 🏆 Monthly Top LLM

**Keep one best-fit local model for your machine, refreshed automatically from `whichllm`.**

[![Tests](https://github.com/bee-san/monthly-top-llm/actions/workflows/tests.yml/badge.svg)](https://github.com/bee-san/monthly-top-llm/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![Discord](https://img.shields.io/discord/754001738184392704?logo=discord&label=Discord)](https://characterdictionary.tokyo/discord)

[Quick start](#quick-start) · [Selection controls](#selection-controls) · [Scheduling](#scheduling) · [Contributing](CONTRIBUTING.md)

</div>

## Why this exists

Local-model recommendations change. Your hardware usually does not.

This script asks [`whichllm`](https://github.com/raymonddettloff/whichllm) for the current best runnable model, resolves a real GGUF when needed, downloads it from Hugging Face, and keeps a tiny state file so unchanged monthly runs stay silent.

It replaces the old model only **after** the new download succeeds.

## Quick start

The helper can bootstrap its Python dependencies through [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bee-san/monthly-top-llm.git
cd monthly-top-llm
python3 update_top_llm.py
```

Default locations:

- Models: `~/.cache/whichllm-top-llm/models/`
- State: `~/.local/state/whichllm-top-llm/current.json`

> Model files can be many gigabytes. Check available space before the first run.

## What it guarantees

- live `whichllm` refresh on each run
- hardware-aware ranking
- real GGUF resolution for synthetic estimates
- silent success when the recommendation is unchanged
- atomic state-file replacement
- old-model cleanup only after a successful new download
- optional Hugging Face token support through `HF_TOKEN`

## Selection controls

| Environment variable | Purpose | Default |
|---|---|---|
| `WHICHLLM_CONTEXT_LENGTH` | Requested context length | `4096` |
| `WHICHLLM_QUANT` | Required quantisation, such as `Q4_K_M` | automatic |
| `WHICHLLM_CPU_ONLY` | Ignore detected GPUs when set to `1` | off |
| `WHICHLLM_TOP_N` | Ranked candidates considered | `10` |
| `WHICHLLM_TASK_PROFILE` | `whichllm` task profile | `general` |
| `WHICHLLM_EVIDENCE_FILTER` | Benchmark evidence filter | `any` |
| `WHICHLLM_MIN_SPEED_TOK_PER_SEC` | Optional speed floor | unset |
| `WHICHLLM_MIN_PARAMS_B` | Optional model-size floor | unset |
| `WHICHLLM_ALLOW_ESTIMATED_TOP` | Let estimated evidence win when `1` | off |
| `WHICHLLM_EFFECTIVE_RAM_GB` | Selector-only RAM override | detected RAM |
| `WHICHLLM_TOP_LLM_DIR` | Model directory | cache path above |
| `WHICHLLM_TOP_LLM_STATE` | State JSON path | state path above |
| `HF_TOKEN` | Hugging Face token for gated models | unset |

Example:

```bash
WHICHLLM_QUANT=Q4_K_M \
WHICHLLM_MIN_SPEED_TOK_PER_SEC=8 \
python3 update_top_llm.py
```

## Scheduling

Monthly at 04:00 on the first day of the month:

```cron
0 4 1 * * /usr/bin/python3 /absolute/path/update_top_llm.py
```

The script prints nothing when the selected model is unchanged, which makes it suitable for quiet cron and Hermes Agent `no_agent` jobs.

## Compatibility note

The selector intentionally uses `whichllm`'s current ranking and GGUF-resolution APIs. Upstream API changes may require a small compatibility update. The test suite isolates state, cleanup, and no-op behaviour without downloading a model.

## Development

```bash
python3 -m unittest discover -s tests -v
python3 -m py_compile update_top_llm.py
```

## Licence

MIT. See [LICENSE](LICENSE).
