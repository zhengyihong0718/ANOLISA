# Copyright 2026 Alibaba Cloud
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for analyze.py LLM failure classification hardening."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_analyze(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        fake_openai.OpenAI = object
        monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("analyze_llm_hardening_test", SCRIPTS / "analyze.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_llm_classify_failure_passes_timeout_and_rejects_invalid_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_analyze(monkeypatch)
    seen: dict[str, object] = {}

    class FakeClient:
        def __init__(self, *, api_key, base_url, timeout=None):
            seen["api_key"] = api_key
            seen["base_url"] = base_url
            seen["timeout"] = timeout
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_kw: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content=json.dumps(
                                        {"category": "tool_error", "key_reason_zh": "工具调用失败"}
                                    )
                                )
                            )
                        ]
                    )
                )
            )

    monkeypatch.setattr(mod, "OpenAI", FakeClient)
    result = mod.llm_classify_failure(
        {"task_id": "T1"},
        {"scores": {}, "task_score": 0.0},
        {},
        "sk-secret-key",
        "https://judge.example/v1",
        "judge-m",
    )
    assert result == {"category": "tool_error", "key_reason_zh": "工具调用失败"}
    assert seen["timeout"] == mod._LLM_CLASSIFY_TIMEOUT

    for bad in (0, -1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout must be a positive finite number"):
            mod.llm_classify_failure(
                {"task_id": "T1"}, {}, {}, "sk-k", "https://judge.example/v1", "judge-m", timeout=bad
            )


def test_llm_classify_failure_redacts_api_key_and_url_userinfo_in_error_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_analyze(monkeypatch)
    secret_key = "sk-live-supersecret-987654"
    secret_url = "https://alice:topsecretpass@judge.example/v1"

    class FailingClient:
        def __init__(self, *, api_key, base_url, timeout=None):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_kw: (_ for _ in ()).throw(
                        RuntimeError(
                            f"401 for {secret_url}/chat/completions invalid key {secret_key}"
                        )
                    )
                )
            )

    monkeypatch.setattr(mod, "OpenAI", FailingClient)
    result = mod.llm_classify_failure(
        {"task_id": "T1"},
        {"scores": {}, "task_score": 0.0},
        {},
        secret_key,
        secret_url,
        "judge-m",
    )
    assert result["category"] == "other"
    reason = result["key_reason_zh"]
    assert reason.startswith("LLM error:")
    assert secret_key not in reason
    assert "topsecretpass" not in reason
    assert "https://***@judge.example/v1" in reason
    assert "***" in reason


@pytest.mark.parametrize(
    ("resp", "expected"),
    [
        (
            SimpleNamespace(choices=[]),
            {"category": "other", "key_reason_zh": "LLM error: empty classification"},
        ),
        (
            SimpleNamespace(choices=[SimpleNamespace(message=None)]),
            {"category": "other", "key_reason_zh": "LLM error: empty classification"},
        ),
        (
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))]),
            {"category": "other", "key_reason_zh": "LLM error: empty classification"},
        ),
        (
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=[
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {"category": "tool_loop", "key_reason_zh": "重复调用失败工具"}
                                    ),
                                }
                            ]
                        )
                    )
                ]
            ),
            {"category": "tool_loop", "key_reason_zh": "重复调用失败工具"},
        ),
    ],
)
def test_llm_classify_failure_handles_empty_choices_none_and_block_content(
    monkeypatch: pytest.MonkeyPatch, resp: object, expected: dict[str, str]
) -> None:
    mod = _load_analyze(monkeypatch)

    class StubClient:
        def __init__(self, *, api_key, base_url, timeout=None):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kw: resp)
            )

    monkeypatch.setattr(mod, "OpenAI", StubClient)
    result = mod.llm_classify_failure(
        {"task_id": "T1"},
        {"scores": {}, "task_score": 0.0},
        {},
        "sk-k",
        "https://judge.example/v1",
        "judge-m",
    )
    assert result == expected
