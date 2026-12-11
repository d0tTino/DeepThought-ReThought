"""Run the real gateway and selector unit tests without heavyweight ML package startup.

Only the root package initializer is bypassed; services, EDA contracts,
NATS types and commitment modules are imported from their real sources.
Discord and NATS transport are faked by the existing test suite.
"""
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType("deepthought")
package.__path__ = [str(ROOT / "src" / "deepthought")]
sys.modules["deepthought"] = package
# Recall is pure Python; avoid unrelated optional vector-store initialization.
memory = types.ModuleType("deepthought.memory")
memory.__path__ = [str(ROOT / "src" / "deepthought" / "memory")]
sys.modules["deepthought.memory"] = memory
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
import pytest

raise SystemExit(pytest.main([
    "-c", os.devnull, "--noconftest", "-p", "no:cacheprovider", "-p", "pytest_asyncio.plugin", "-q",
    str(ROOT / "tests/unit/services/test_discord_gateway_service.py"),
    str(ROOT / "tests/unit/services/test_selector_service.py"),
    str(ROOT / "tests/unit/services/test_context_efficiency.py"),
    str(ROOT / "tests/unit/services/test_conversation_pipeline.py"),
    str(ROOT / "tests/unit/modules/test_adaptive_inference.py"),
    str(ROOT / "tests/unit/modules/test_intellectual_quality.py"),
    str(ROOT / "tests/unit/modules/test_answer_review.py"),
    str(ROOT / "tests/unit/modules/test_hypothesis_review.py"),
    str(ROOT / "tests/unit/modules/test_discourse_context.py"),
    str(ROOT / "tests/unit/modules/test_model_resilience.py"),
    str(ROOT / "tests/unit/test_scoped_recall.py"),
    str(ROOT / "tests/unit/test_durable_reports.py"),
    str(ROOT / "tests/unit/services/test_discord_episode_policy.py"),
    str(ROOT / "tests/unit/services/test_discord_memory_reset.py"),
    str(ROOT / "tests/unit/eda/test_publisher.py"),
]))
