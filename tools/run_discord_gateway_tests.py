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
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
import pytest

raise SystemExit(pytest.main([
    "-c", os.devnull, "--noconftest", "-p", "pytest_asyncio.plugin", "-q",
    str(ROOT / "tests/unit/services/test_discord_gateway_service.py"),
    str(ROOT / "tests/unit/services/test_selector_service.py"),
]))
