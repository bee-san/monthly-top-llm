#!/usr/bin/env python3
"""Network-free tests for Monthly Top LLM state and cleanup behaviour."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "update_top_llm.py"
SPEC = importlib.util.spec_from_file_location("update_top_llm", SCRIPT)
assert SPEC and SPEC.loader
UPDATER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(UPDATER)


def ranked_fixture(repo_id: str = "example/model", filename: str = "model.Q4_K_M.gguf"):
    model = SimpleNamespace(id=repo_id)
    variant = SimpleNamespace(filename=filename, quant_type="Q4_K_M")
    ranked = SimpleNamespace(
        model=SimpleNamespace(id=repo_id),
        quality_score=0.9,
        estimated_tok_per_sec=12.5,
        fit_type="ram",
        vram_required_bytes=0,
    )
    return model, variant, ranked


class MonthlyTopLLMTests(unittest.TestCase):
    def test_safe_name_removes_path_separators(self) -> None:
        self.assertEqual(
            UPDATER._safe_name("owner/model", "weights/model.gguf"),
            "owner--model--weights--model.gguf",
        )

    def test_unchanged_existing_model_is_silent_and_not_downloaded(self) -> None:
        model, variant, ranked = ranked_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            state_path = root / "state" / "current.json"
            target = model_dir / UPDATER._safe_name(model.id, variant.filename)
            (target / variant.filename).parent.mkdir(parents=True)
            (target / variant.filename).write_text("fixture")
            state_path.parent.mkdir(parents=True)
            state_path.write_text(
                json.dumps(
                    {
                        "signature": f"{model.id}\n{variant.filename}",
                        "target_dir": str(target),
                    }
                )
            )
            env = {
                "WHICHLLM_TOP_LLM_DIR": str(model_dir),
                "WHICHLLM_TOP_LLM_STATE": str(state_path),
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(UPDATER, "_ensure_deps"),
                mock.patch.object(UPDATER, "_rank_top_runnable", return_value=(model, variant, ranked)),
                mock.patch.object(UPDATER, "_download") as download,
            ):
                self.assertEqual(UPDATER.main(), 0)
            download.assert_not_called()

    def test_new_download_updates_state_then_removes_old_model(self) -> None:
        model, variant, ranked = ranked_fixture("example/new-model", "new.gguf")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            state_path = root / "state" / "current.json"
            old_dir = model_dir / "old-model"
            old_dir.mkdir(parents=True)
            (old_dir / "old.gguf").write_text("old")
            state_path.parent.mkdir(parents=True)
            state_path.write_text(
                json.dumps(
                    {
                        "signature": "example/old-model\nold.gguf",
                        "target_dir": str(old_dir),
                    }
                )
            )

            def fake_download(repo_id: str, filename: str | None, target_dir: Path) -> None:
                self.assertEqual(repo_id, model.id)
                target_dir.mkdir(parents=True, exist_ok=True)
                assert filename
                (target_dir / filename).write_text("new")

            env = {
                "WHICHLLM_TOP_LLM_DIR": str(model_dir),
                "WHICHLLM_TOP_LLM_STATE": str(state_path),
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(UPDATER, "_ensure_deps"),
                mock.patch.object(UPDATER, "_rank_top_runnable", return_value=(model, variant, ranked)),
                mock.patch.object(UPDATER, "_download", side_effect=fake_download),
            ):
                self.assertEqual(UPDATER.main(), 0)

            state = json.loads(state_path.read_text())
            self.assertEqual(state["repo_id"], model.id)
            self.assertEqual(state["filename"], variant.filename)
            self.assertFalse(old_dir.exists())
            self.assertTrue(Path(state["target_dir"]).joinpath(variant.filename).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
