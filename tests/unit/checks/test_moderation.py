"""Tests for moderation guardrail."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from guardrails.checks.text.moderation import Category, ModerationCfg, moderation


class _StubModerationClient:
    """Stub moderations client that returns prerecorded results."""

    def __init__(self, categories: dict[str, bool]) -> None:
        self._categories = categories

    async def create(self, model: str, input: str) -> Any:
        _ = (model, input)

        categories = self._categories

        class _Result:
            def model_dump(self) -> dict[str, Any]:
                return {"categories": categories}

        return SimpleNamespace(results=[_Result()])


@pytest.mark.asyncio
async def test_moderation_triggers_on_flagged_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requested categories flagged True should trigger the guardrail."""
    stub_client = SimpleNamespace(moderations=_StubModerationClient({"hate": True, "violence": False}))

    monkeypatch.setattr("guardrails.checks.text.moderation._get_moderation_client", lambda: stub_client)

    cfg = ModerationCfg(categories=[Category.HATE, Category.VIOLENCE])
    result = await moderation(None, "text", cfg)

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["flagged_categories"] == ["hate"]  # noqa: S101


@pytest.mark.asyncio
async def test_moderation_handles_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing results should return an informative error."""

    async def create_empty(**_: Any) -> Any:
        return SimpleNamespace(results=[])

    stub_client = SimpleNamespace(moderations=SimpleNamespace(create=create_empty))

    monkeypatch.setattr("guardrails.checks.text.moderation._get_moderation_client", lambda: stub_client)

    cfg = ModerationCfg(categories=[Category.HARASSMENT])
    result = await moderation(None, "text", cfg)

    assert result.tripwire_triggered is False  # noqa: S101
    assert result.info["error"] == "No moderation results returned"  # noqa: S101


@pytest.mark.asyncio
async def test_moderation_uses_context_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moderation should use the client from context when available."""
    from openai import AsyncOpenAI

    # Track whether context client was used
    context_client_used = False

    async def track_create(**_: Any) -> Any:
        nonlocal context_client_used
        context_client_used = True

        class _Result:
            def model_dump(self) -> dict[str, Any]:
                return {"categories": {"hate": False, "violence": False}}

        return SimpleNamespace(results=[_Result()])

    # Create a context with a guardrail_llm client
    context_client = AsyncOpenAI(api_key="test-context-key", base_url="https://api.openai.com/v1")
    monkeypatch.setattr(context_client, "moderations", SimpleNamespace(create=track_create))

    ctx = SimpleNamespace(guardrail_llm=context_client)

    cfg = ModerationCfg(categories=[Category.HATE])
    result = await moderation(ctx, "test text", cfg)

    # Verify the context client was used
    assert context_client_used is True  # noqa: S101
    assert result.tripwire_triggered is False  # noqa: S101


@pytest.mark.asyncio
async def test_moderation_falls_back_for_third_party_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moderation should fall back to environment client for third-party providers."""
    from openai import AsyncOpenAI, NotFoundError

    # Create fallback client that tracks usage
    fallback_used = False

    async def track_fallback_create(**_: Any) -> Any:
        nonlocal fallback_used
        fallback_used = True

        class _Result:
            def model_dump(self) -> dict[str, Any]:
                return {"categories": {"hate": False}}

        return SimpleNamespace(results=[_Result()])

    fallback_client = SimpleNamespace(moderations=SimpleNamespace(create=track_fallback_create))
    monkeypatch.setattr("guardrails.checks.text.moderation._get_moderation_client", lambda: fallback_client)

    # Create a mock httpx.Response for NotFoundError
    mock_response = SimpleNamespace(
        status_code=404,
        headers={},
        text="404 page not found",
        json=lambda: {"error": {"message": "Not found", "type": "invalid_request_error"}},
    )

    # Create a context client that simulates a third-party provider
    # When moderation is called, it should raise NotFoundError
    async def raise_not_found(**_: Any) -> Any:
        raise NotFoundError("404 page not found", response=mock_response, body=None)  # type: ignore[arg-type]

    third_party_client = AsyncOpenAI(api_key="third-party-key", base_url="https://localhost:8080/v1")
    monkeypatch.setattr(third_party_client, "moderations", SimpleNamespace(create=raise_not_found))
    ctx = SimpleNamespace(guardrail_llm=third_party_client)

    cfg = ModerationCfg(categories=[Category.HATE])
    result = await moderation(ctx, "test text", cfg)

    # Verify the fallback client was used (not the third-party one)
    assert fallback_used is True  # noqa: S101
    assert result.tripwire_triggered is False  # noqa: S101


@pytest.mark.asyncio
async def test_moderation_uses_sync_context_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moderation should support synchronous OpenAI clients from context."""
    from openai import OpenAI

    # Track whether sync context client was used
    sync_client_used = False

    def track_sync_create(**_: Any) -> Any:
        nonlocal sync_client_used
        sync_client_used = True

        class _Result:
            def model_dump(self) -> dict[str, Any]:
                return {"categories": {"hate": False, "violence": False}}

        return SimpleNamespace(results=[_Result()])

    # Create a sync context client
    sync_client = OpenAI(api_key="test-sync-key", base_url="https://api.openai.com/v1")
    monkeypatch.setattr(sync_client, "moderations", SimpleNamespace(create=track_sync_create))

    ctx = SimpleNamespace(guardrail_llm=sync_client)

    cfg = ModerationCfg(categories=[Category.HATE, Category.VIOLENCE])
    result = await moderation(ctx, "test text", cfg)

    # Verify the sync context client was used (via asyncio.to_thread)
    assert sync_client_used is True  # noqa: S101
    assert result.tripwire_triggered is False  # noqa: S101


@pytest.mark.asyncio
async def test_moderation_falls_back_for_azure_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moderation should fall back to OpenAI client for Azure clients (no moderation endpoint)."""
    try:
        from openai import AsyncAzureOpenAI, NotFoundError
    except ImportError:
        pytest.skip("Azure OpenAI not available")

    # Track whether fallback was used
    fallback_used = False

    async def track_fallback_create(**_: Any) -> Any:
        nonlocal fallback_used
        fallback_used = True

        class _Result:
            def model_dump(self) -> dict[str, Any]:
                return {"categories": {"hate": False, "violence": False}}

        return SimpleNamespace(results=[_Result()])

    # Mock the fallback client
    fallback_client = SimpleNamespace(moderations=SimpleNamespace(create=track_fallback_create))
    monkeypatch.setattr("guardrails.checks.text.moderation._get_moderation_client", lambda: fallback_client)

    # Create a mock httpx.Response for NotFoundError
    mock_response = SimpleNamespace(
        status_code=404,
        headers={},
        text="404 page not found",
        json=lambda: {"error": {"message": "Not found", "type": "invalid_request_error"}},
    )

    # Create an Azure context client that raises NotFoundError for moderation
    async def raise_not_found(**_: Any) -> Any:
        raise NotFoundError("404 page not found", response=mock_response, body=None)  # type: ignore[arg-type]

    azure_client = AsyncAzureOpenAI(
        api_key="test-azure-key",
        api_version="2024-02-01",
        azure_endpoint="https://test.openai.azure.com",
    )
    monkeypatch.setattr(azure_client, "moderations", SimpleNamespace(create=raise_not_found))

    ctx = SimpleNamespace(guardrail_llm=azure_client)

    cfg = ModerationCfg(categories=[Category.HATE, Category.VIOLENCE])
    result = await moderation(ctx, "test text", cfg)

    # Verify the fallback client was used (not the Azure one)
    assert fallback_used is True  # noqa: S101
    assert result.tripwire_triggered is False  # noqa: S101


def _all_category_flags(**overrides: bool) -> dict[str, bool]:
    """Return a complete LLM category map with optional overrides."""
    flags = {category.value: False for category in Category}
    flags.update(overrides)
    return flags


def _llm_completion(categories: dict[str, bool], confidence: float = 0.91) -> SimpleNamespace:
    """Build a chat completion response containing moderation JSON."""
    payload = json.dumps({"categories": categories, "confidence": confidence})
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )


def test_default_moderation_config_keeps_openai_provider() -> None:
    """Existing category-only configs should keep the OpenAI moderation backend."""
    cfg = ModerationCfg(categories=[Category.HATE])

    assert cfg.provider == "openai"  # noqa: S101
    assert cfg.model is None  # noqa: S101


def test_llm_provider_requires_model() -> None:
    """LLM moderation must name a chat model before any provider call."""
    with pytest.raises(ValidationError, match='model is required when provider is "llm"'):
        ModerationCfg(categories=[Category.HATE], provider="llm")


def test_openai_provider_rejects_unused_model() -> None:
    """A chat model without the LLM provider should be rejected at config time."""
    with pytest.raises(ValidationError, match='model is only supported when provider is "llm"'):
        ModerationCfg(categories=[Category.HATE], model="local-guard")


@pytest.mark.asyncio
async def test_llm_moderation_flags_requested_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM moderation should trip only for requested categories returned as true."""
    captured: dict[str, Any] = {}

    async def create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return _llm_completion(_all_category_flags(hate=True, violence=True))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(
        "guardrails.checks.text.moderation._get_moderation_client",
        lambda: (_ for _ in ()).throw(AssertionError("OpenAI moderation fallback should not run")),
    )

    cfg = ModerationCfg(categories=[Category.HATE], provider="llm", model="local-guard")
    result = await moderation(SimpleNamespace(guardrail_llm=client), "harmful text", cfg)

    assert captured["model"] == "local-guard"  # noqa: S101
    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["flagged_categories"] == ["hate"]  # noqa: S101
    assert result.info["category_details"] == {"hate": True}  # noqa: S101
    assert result.info["confidence"] == 0.91  # noqa: S101
    assert result.execution_failed is False  # noqa: S101


@pytest.mark.asyncio
async def test_llm_moderation_does_not_call_openai_moderation_api() -> None:
    """The LLM provider must classify locally and skip the hosted moderation endpoint."""
    moderation_called = False

    async def create_chat(**_: Any) -> Any:
        return _llm_completion(_all_category_flags())

    async def create_moderation(**_: Any) -> Any:
        nonlocal moderation_called
        moderation_called = True
        raise AssertionError("hosted moderation API should not be called")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_chat)),
        moderations=SimpleNamespace(create=create_moderation),
    )
    cfg = ModerationCfg(categories=[Category.VIOLENCE], provider="llm", model="local-guard")
    result = await moderation(SimpleNamespace(guardrail_llm=client), "hello", cfg)

    assert moderation_called is False  # noqa: S101
    assert result.tripwire_triggered is False  # noqa: S101
    assert result.info["flagged_categories"] == []  # noqa: S101


@pytest.mark.asyncio
async def test_llm_moderation_supports_sync_clients() -> None:
    """LLM moderation should invoke synchronous chat clients."""
    sync_client_used = False

    def create(**_: Any) -> Any:
        nonlocal sync_client_used
        sync_client_used = True
        return _llm_completion(_all_category_flags(violence=True), confidence=0.8)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    cfg = ModerationCfg(categories=[Category.VIOLENCE], provider="llm", model="local-guard")
    result = await moderation(SimpleNamespace(guardrail_llm=client), "violent text", cfg)

    assert sync_client_used is True  # noqa: S101
    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["flagged_categories"] == ["violence"]  # noqa: S101


@pytest.mark.asyncio
async def test_llm_moderation_requires_context_client() -> None:
    """LLM moderation should fail before any provider call when no client is available."""
    cfg = ModerationCfg(categories=[Category.HATE], provider="llm", model="local-guard")

    with pytest.raises(ValueError, match="guardrail LLM client"):
        await moderation(None, "text", cfg)


@pytest.mark.asyncio
async def test_llm_moderation_empty_response_raises() -> None:
    """An empty LLM classification should raise instead of allowing the text through."""

    async def create(**_: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=""))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=0, total_tokens=3),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    cfg = ModerationCfg(categories=[Category.HATE], provider="llm", model="local-guard")

    with pytest.raises(ValueError, match="empty classification response"):
        await moderation(SimpleNamespace(guardrail_llm=client), "text", cfg)


@pytest.mark.asyncio
async def test_llm_moderation_malformed_response_raises(caplog: pytest.LogCaptureFixture) -> None:
    """Malformed LLM output should raise without logging the model payload."""

    async def create(**_: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"secret":"private-payload"}'))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4, total_tokens=7),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    cfg = ModerationCfg(categories=[Category.HATE], provider="llm", model="local-guard")

    with pytest.raises(ValueError, match="Moderation response validation failed") as exc_info:
        await moderation(SimpleNamespace(guardrail_llm=client), "private-input", cfg)

    assert "private-payload" not in str(exc_info.value)  # noqa: S101
    assert "private-input" not in str(exc_info.value)  # noqa: S101
    assert exc_info.value.__context__ is None  # noqa: S101
    assert "private-payload" not in caplog.text  # noqa: S101
    assert "private-input" not in caplog.text  # noqa: S101


@pytest.mark.asyncio
async def test_llm_moderation_provider_error_raises() -> None:
    """Chat provider failures should propagate like OpenAI moderation failures."""

    async def create(**_: Any) -> Any:
        raise RuntimeError("local-provider-unavailable")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    cfg = ModerationCfg(categories=[Category.HATE], provider="llm", model="local-guard")

    with pytest.raises(RuntimeError, match="local-provider-unavailable"):
        await moderation(SimpleNamespace(guardrail_llm=client), "text", cfg)


def test_api_provider_requires_http_endpoint() -> None:
    """Third-party moderation must name a plain HTTP(S) endpoint before any call."""
    with pytest.raises(ValidationError, match='endpoint is required when provider is "api"'):
        ModerationCfg(categories=[Category.HATE], provider="api")

    with pytest.raises(ValidationError, match="http or https URL"):
        ModerationCfg(categories=[Category.HATE], provider="api", endpoint="file:///tmp/moderate")

    with pytest.raises(ValidationError, match="must not include credentials") as exc_info:
        ModerationCfg(
            categories=[Category.HATE],
            provider="api",
            endpoint="https://user:secret@moderation.example/check",
            api_key="super-secret-token",
        )
    assert "super-secret-token" not in str(exc_info.value)  # noqa: S101
    assert "user:secret@" not in str(exc_info.value)  # noqa: S101

    with pytest.raises(ValidationError, match="http or https URL"):
        ModerationCfg(
            categories=[Category.HATE],
            provider="api",
            endpoint="https://moderation.example/check\r\nX-Injected: yes",
        )

    with pytest.raises(ValidationError, match="api_key must not contain control characters") as key_exc:
        ModerationCfg(
            categories=[Category.HATE],
            provider="api",
            endpoint="https://moderation.example/check",
            api_key="super-secret-token\r\nX-Injected: yes",
        )
    assert "super-secret-token" not in str(key_exc.value)  # noqa: S101


def test_api_provider_rejects_unused_model() -> None:
    """A chat model is not part of the fixed third-party moderation contract."""
    with pytest.raises(ValidationError, match='model is only supported when provider is "llm"'):
        ModerationCfg(
            categories=[Category.HATE],
            provider="api",
            endpoint="https://moderation.example/check",
            model="local-guard",
        )


@pytest.mark.asyncio
async def test_api_moderation_posts_fixed_schema_and_flags_requested_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    """Third-party moderation should send the fixed request and honor the fixed response."""
    captured: dict[str, Any] = {}

    def post(endpoint: str, payload: dict[str, Any], api_key: str | None) -> str:
        captured["endpoint"] = endpoint
        captured["payload"] = payload
        captured["api_key"] = api_key
        return json.dumps({"categories": _all_category_flags(hate=True, violence=True), "confidence": 0.88})

    monkeypatch.setattr("guardrails.checks.text.moderation._post_moderation_api", post)
    cfg = ModerationCfg(
        categories=[Category.HATE],
        provider="api",
        endpoint="https://moderation.example/check",
        api_key="test-token",
    )
    result = await moderation(None, "harmful text", cfg)

    assert captured["endpoint"] == "https://moderation.example/check"  # noqa: S101
    assert captured["payload"] == {"input": "harmful text", "categories": ["hate"]}  # noqa: S101
    assert captured["api_key"] == "test-token"  # noqa: S101
    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["flagged_categories"] == ["hate"]  # noqa: S101
    assert result.info["category_details"] == {"hate": True}  # noqa: S101
    assert result.info["confidence"] == 0.88  # noqa: S101
    assert "api_key" not in result.info  # noqa: S101


@pytest.mark.asyncio
async def test_api_moderation_rejects_malformed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """A response outside the fixed schema should fail without retaining the payload."""

    def post(endpoint: str, payload: dict[str, Any], api_key: str | None) -> str:
        _ = (endpoint, payload, api_key)
        return '{"secret":"private-payload"}'

    monkeypatch.setattr("guardrails.checks.text.moderation._post_moderation_api", post)
    cfg = ModerationCfg(categories=[Category.HATE], provider="api", endpoint="https://moderation.example/check")

    with pytest.raises(ValueError, match="Moderation response validation failed") as exc_info:
        await moderation(None, "private-input", cfg)

    assert "private-payload" not in str(exc_info.value)  # noqa: S101
    assert "private-input" not in str(exc_info.value)  # noqa: S101
    assert exc_info.value.__context__ is None  # noqa: S101


@pytest.mark.asyncio
async def test_api_moderation_rejects_coerced_category_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Category flags must be JSON booleans rather than coerced strings or integers."""

    def post(endpoint: str, payload: dict[str, Any], api_key: str | None) -> str:
        _ = (endpoint, payload, api_key)
        categories = _all_category_flags()
        categories["hate"] = "false"  # type: ignore[assignment]
        return json.dumps({"categories": categories, "confidence": 0.4})

    monkeypatch.setattr("guardrails.checks.text.moderation._post_moderation_api", post)
    cfg = ModerationCfg(categories=[Category.HATE], provider="api", endpoint="https://moderation.example/check")

    with pytest.raises(ValueError, match="Moderation response validation failed"):
        await moderation(None, "text", cfg)


@pytest.mark.asyncio
async def test_api_moderation_request_failure_is_generic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transport failures should raise a generic error and skip the OpenAI fallback."""

    def post(endpoint: str, payload: dict[str, Any], api_key: str | None) -> str:
        _ = (endpoint, payload, api_key)
        raise ValueError("Moderation API request failed")

    monkeypatch.setattr("guardrails.checks.text.moderation._post_moderation_api", post)
    monkeypatch.setattr(
        "guardrails.checks.text.moderation._get_moderation_client",
        lambda: (_ for _ in ()).throw(AssertionError("OpenAI moderation fallback should not run")),
    )
    cfg = ModerationCfg(categories=[Category.HATE], provider="api", endpoint="https://moderation.example/check")

    with pytest.raises(ValueError, match="Moderation API request failed"):
        await moderation(None, "text", cfg)


@pytest.mark.asyncio
async def test_api_moderation_header_error_does_not_leak_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unexpected transport ValueError text must not retain the bearer token."""

    class _Opener:
        def open(self, request: Any, timeout: float) -> Any:
            _ = (request, timeout)
            raise ValueError("Invalid header value b'Bearer super-secret-token'")

    monkeypatch.setattr(
        "guardrails.checks.text.moderation.urllib.request.build_opener",
        lambda *_args, **_kwargs: _Opener(),
    )
    cfg = ModerationCfg(
        categories=[Category.HATE],
        provider="api",
        endpoint="https://moderation.example/check",
        api_key="super-secret-token",
    )

    with pytest.raises(ValueError, match="Moderation API request failed") as exc_info:
        await moderation(None, "text", cfg)

    assert "super-secret-token" not in str(exc_info.value)  # noqa: S101
    assert exc_info.value.__context__ is None  # noqa: S101


@pytest.mark.asyncio
async def test_api_moderation_http_contract_and_rejects_redirects() -> None:
    """A local HTTP service must receive the fixed request and cannot redirect the call."""
    captured: dict[str, Any] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            captured["body"] = json.loads(self.rfile.read(length))
            captured["authorization"] = self.headers.get("Authorization")
            payload = json.dumps({"categories": _all_category_flags(violence=True), "confidence": 0.7}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", "https://example.invalid/elsewhere")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    redirect_server = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    threads = [
        threading.Thread(target=server.serve_forever, daemon=True),
        threading.Thread(target=redirect_server.serve_forever, daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        cfg = ModerationCfg(
            categories=[Category.VIOLENCE],
            provider="api",
            endpoint=f"http://127.0.0.1:{server.server_port}/moderate",
            api_key="token",
        )
        result = await moderation(None, "violent text", cfg)
        redirect_cfg = ModerationCfg(
            categories=[Category.VIOLENCE],
            provider="api",
            endpoint=f"http://127.0.0.1:{redirect_server.server_port}/moderate",
        )
        with pytest.raises(ValueError, match="redirects are not supported"):
            await moderation(None, "violent text", redirect_cfg)
    finally:
        server.shutdown()
        redirect_server.shutdown()
        server.server_close()
        redirect_server.server_close()

    assert captured["authorization"] == "Bearer token"  # noqa: S101
    assert captured["body"] == {"input": "violent text", "categories": ["violence"]}  # noqa: S101
    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["flagged_categories"] == ["violence"]  # noqa: S101
