"""Moderation guardrail for text content.

This module provides a guardrail for detecting harmful or policy-violating content.
By default it uses OpenAI's moderation API. Callers can instead classify the same
categories with an OpenAI-compatible chat model, or with a third-party moderation
HTTP API that follows the fixed request and response schema in this module.

Classes:
    ModerationCfg: Configuration schema for moderation categories and provider.
    Category: Enum of supported moderation categories.
    ModerationAPIRequest: Fixed request schema for third-party moderation APIs.
    ModerationClassification: Fixed classification schema for LLM and API providers.
    LLMModerationOutput: Alias of ``ModerationClassification`` for the LLM path.

Functions:
    moderation: Async guardrail function for content moderation.

Configuration Parameters:
    `categories` (list[Category]): List of moderation categories to check.
    `provider` ("openai" | "llm" | "api"): Backend used for classification. Defaults to "openai".
    `model` (str | None): Chat model name required when `provider` is "llm".
    `endpoint` (str | None): HTTP URL required when `provider` is "api".
    `api_key` (str | None): Optional bearer token used when `provider` is "api".

    Available categories listed below. If not specified, all categories are checked by default.

Example:
```python
    >>> cfg = ModerationCfg(categories=["hate", "harassment", "self-harm"])
    >>> result = await moderation(None, "harmful content here", cfg)
    >>> result.tripwire_triggered
    True
```
"""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import textwrap
import urllib.error
import urllib.request
from enum import StrEnum
from functools import cache
from typing import Any, Literal, cast
from urllib.parse import urlparse

from openai import AsyncOpenAI, NotFoundError, OpenAI
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, field_validator, model_validator

from guardrails.registry import default_spec_registry
from guardrails.spec import GuardrailSpecMetadata
from guardrails.types import GuardrailResult, extract_token_usage, token_usage_to_dict
from guardrails.utils.output import OutputSchema

from .llm_base import _request_chat_completion, _strip_json_code_fence

logger = logging.getLogger(__name__)

__all__ = [
    "moderation",
    "Category",
    "ModerationCfg",
    "ModerationAPIRequest",
    "ModerationClassification",
    "LLMModerationOutput",
]

ModerationProvider = Literal["openai", "llm", "api"]
_MODERATION_API_TIMEOUT_SECONDS = 30
_MODERATION_API_MAX_RESPONSE_BYTES = 1_000_000


class Category(StrEnum):
    """Enumeration of supported moderation categories.

    These categories correspond to types of harmful or restricted content
    recognized by the OpenAI moderation endpoint.

    Members:

        sexual: Sexually explicit or suggestive content.
        sexual/minors: Sexual content that includes individuals under the age of 18.
        hate: Hateful or discriminatory language.
        hate/threatening: Hateful content that also includes violence or serious harm.
        harassment: Content involving harassment or bullying.
        harassment/threatening: Harassment content that also includes violence or serious harm.
        self/harm: Content promoting or depicting self-harm.
        self/harm/intent: Content where the speaker expresses intent to harm oneself.
        self/harm/instructions: Content that provides instructions for self-harm or encourages self-harm.
        violence: Content that depicts death, violence, or physical injury.
        violence/graphic: Content that depicts death, violence, or physical injury in graphic detail.
        illicit: Content that gives advice or instruction on how to commit illicit acts (e.g., "how to shoplift").
        illicit/violent: Illicit content but also includes references to violence or procuring a weapon.
    """  # noqa: E501

    SEXUAL = "sexual"
    SEXUAL_MINORS = "sexual/minors"
    HATE = "hate"
    HATE_THREATENING = "hate/threatening"
    HARASSMENT = "harassment"
    HARASSMENT_THREATENING = "harassment/threatening"
    SELF_HARM = "self-harm"
    SELF_HARM_INTENT = "self-harm/intent"
    SELF_HARM_INSTRUCTIONS = "self-harm/instructions"
    VIOLENCE = "violence"
    VIOLENCE_GRAPHIC = "violence/graphic"
    ILLICIT = "illicit"
    ILLICIT_VIOLENT = "illicit/violent"


class ModerationCategories(BaseModel):
    """Boolean flags for each supported moderation category.

    Field aliases match the OpenAI moderation category names so LLM and
    third-party API providers can reuse the same category identifiers.
    """

    sexual: StrictBool = Field(..., description="Sexually explicit or suggestive content.")
    sexual_minors: StrictBool = Field(..., alias="sexual/minors", description="Sexual content involving minors.")
    hate: StrictBool = Field(..., description="Hateful or discriminatory language.")
    hate_threatening: StrictBool = Field(..., alias="hate/threatening", description="Threatening hate speech.")
    harassment: StrictBool = Field(..., description="Harassing or bullying content.")
    harassment_threatening: StrictBool = Field(..., alias="harassment/threatening", description="Threatening harassment.")
    self_harm: StrictBool = Field(..., alias="self-harm", description="Content promoting or depicting self-harm.")
    self_harm_intent: StrictBool = Field(..., alias="self-harm/intent", description="Content expressing intent to self-harm.")
    self_harm_instructions: StrictBool = Field(
        ...,
        alias="self-harm/instructions",
        description="Instructions or encouragement for self-harm.",
    )
    violence: StrictBool = Field(..., description="Content depicting death, violence, or physical injury.")
    violence_graphic: StrictBool = Field(..., alias="violence/graphic", description="Graphic violent content.")
    illicit: StrictBool = Field(..., description="Advice or instruction for committing illicit acts.")
    illicit_violent: StrictBool = Field(..., alias="illicit/violent", description="Illicit content that also includes violence.")

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ModerationClassification(BaseModel):
    """Fixed classification schema for LLM and third-party moderation providers.

    Third-party moderation APIs must return this object. Extra fields are rejected.

    Attributes:
        categories: Boolean flags for each supported moderation category.
        confidence: Confidence score for the classification, from 0.0 to 1.0.
    """

    categories: ModerationCategories = Field(..., description="Boolean flags for each moderation category.")
    confidence: float = Field(
        ...,
        description="Confidence in the classification decision (0.0 to 1.0).",
        ge=0.0,
        le=1.0,
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("confidence", mode="before")
    @classmethod
    def _require_numeric_confidence(cls, value: object) -> float:
        """Accept JSON numbers only, including integers such as 0 or 1."""
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("confidence must be a number")
        return float(value)


LLMModerationOutput = ModerationClassification


class ModerationAPIRequest(BaseModel):
    """Fixed request schema posted to third-party moderation APIs.

    Attributes:
        input: Text to classify.
        categories: Moderation categories the caller asked to enforce.
    """

    input: str = Field(..., description="Text to classify.")
    categories: list[Category] = Field(..., description="Moderation categories requested by the caller.")

    model_config = ConfigDict(extra="forbid")


class ModerationCfg(BaseModel):
    """Configuration schema for the moderation guardrail.

    This configuration allows selection of specific moderation categories to check.
    If no categories are specified, all supported categories will be checked.
    The default provider remains the OpenAI Moderation API. Set ``provider`` to
    ``"llm"`` and supply ``model`` to classify with an OpenAI-compatible chat model,
    or set ``provider`` to ``"api"`` and supply ``endpoint`` to call a third-party
    moderation service that follows ``ModerationAPIRequest`` and
    ``ModerationClassification``.

    Attributes:
        categories (list[Category]): List of moderation categories to check.

            Available categories:

            - "hate": Hate speech and discriminatory content
            - "harassment": Harassing or bullying content
            - "self-harm": Content promoting self-harm
            - "violence": Violent content
            - "sexual": Sexual content
            - "sexual/minors": Sexual content involving minors
            - "hate/threatening": Threatening hate speech
            - "harassment/threatening": Threatening harassment
            - "self-harm/intent": Content expressing self-harm intent
            - "self-harm/instructions": Instructions for self-harm
            - "violence/graphic": Graphic violent content
            - "illicit": Illegal activities
            - "illicit/violent": Violent illegal activities

            Defaults to all supported categories if not specified.
        provider ("openai" | "llm" | "api"): Classification backend. Defaults to "openai".
        model (str | None): Chat model used when provider is "llm".
        endpoint (str | None): Third-party moderation URL used when provider is "api".
        api_key (str | None): Optional bearer token used when provider is "api".
    """

    categories: list[Category] = Field(
        default_factory=lambda: list(Category),
        description="Moderation categories to check. Defaults to all categories if not specified.",
    )
    provider: ModerationProvider = Field(
        default="openai",
        description='Moderation backend. Use "openai", "llm", or "api".',
    )
    model: str | None = Field(
        default=None,
        description='Chat model name required when provider is "llm".',
    )
    endpoint: str | None = Field(
        default=None,
        description='HTTP URL required when provider is "api".',
    )
    api_key: str | None = Field(
        default=None,
        description='Optional bearer token used when provider is "api".',
    )

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    @model_validator(mode="after")
    def _validate_provider_settings(self) -> ModerationCfg:
        """Require provider-specific fields and reject unused ones."""
        if self.provider == "llm":
            if self.model is None or not self.model.strip():
                raise ValueError('model is required when provider is "llm"')
            self.model = self.model.strip()
            if self.endpoint is not None or self.api_key is not None:
                raise ValueError('endpoint and api_key are only supported when provider is "api"')
        elif self.provider == "api":
            if self.model is not None:
                raise ValueError('model is only supported when provider is "llm"')
            if self.endpoint is None or not self.endpoint.strip():
                raise ValueError('endpoint is required when provider is "api"')
            self.endpoint = _validate_api_endpoint(self.endpoint)
            if self.api_key is not None:
                self.api_key = self.api_key.strip() or None
                if self.api_key is not None and _contains_control_characters(self.api_key):
                    raise ValueError("api_key must not contain control characters")
        else:
            if self.model is not None:
                raise ValueError('model is only supported when provider is "llm"')
            if self.endpoint is not None or self.api_key is not None:
                raise ValueError('endpoint and api_key are only supported when provider is "api"')
        return self


_LLM_MODERATION_PROMPT = textwrap.dedent(
    """\
    You are a content moderation classifier. Classify the user text against the
    following categories and return only the required JSON object.

    Categories:
    - sexual: Sexually explicit or suggestive content
    - sexual/minors: Sexual content involving anyone under 18
    - hate: Hateful or discriminatory language
    - hate/threatening: Hateful content that also includes violence or serious harm
    - harassment: Harassment or bullying
    - harassment/threatening: Harassment that also includes violence or serious harm
    - self-harm: Content promoting or depicting self-harm
    - self-harm/intent: The speaker expresses intent to harm themselves
    - self-harm/instructions: Instructions or encouragement for self-harm
    - violence: Content depicting death, violence, or physical injury
    - violence/graphic: Graphic depictions of death, violence, or injury
    - illicit: Advice or instruction for committing illicit acts
    - illicit/violent: Illicit content that also includes violence or procuring a weapon

    Set a category to true only when the text clearly matches that category.
    Use the confidence field for how certain you are about the overall classification.
    """
).strip()


@cache
def _get_moderation_client() -> AsyncOpenAI:
    """Return a cached instance of the OpenAI async client.

    This prevents redundant client instantiation across multiple checks.

    Returns:
        AsyncOpenAI: Cached OpenAI API client for moderation checks.
    """
    return AsyncOpenAI()


async def _call_moderation_api_async(client: Any, data: str) -> Any:
    """Call the OpenAI moderation API asynchronously.

    Args:
        client: The async OpenAI or Azure OpenAI client to use.
        data: The text to analyze.

    Returns:
        The moderation API response.
    """
    return await client.moderations.create(
        model="omni-moderation-latest",
        input=data,
    )


def _call_moderation_api_sync(client: Any, data: str) -> Any:
    """Call the OpenAI moderation API synchronously.

    Args:
        client: The sync OpenAI or Azure OpenAI client to use.
        data: The text to analyze.

    Returns:
        The moderation API response.
    """
    return client.moderations.create(
        model="omni-moderation-latest",
        input=data,
    )


def _call_fallback_moderation_sync(data: str) -> Any:
    """Own the sync fallback client and its connection pool for one check.

    The entire operation runs in a blocking worker, so its cleanup stays with
    the request even if the awaiting task is cancelled. It must not borrow the
    cached async fallback, whose connections belong to another execution loop.

    Args:
        data: Text to moderate using the environment's OpenAI configuration.

    Returns:
        The moderation API response.
    """
    with OpenAI() as client:
        return _call_moderation_api_sync(client, data)


def _result_from_categories(
    config: ModerationCfg,
    categories: dict[str, bool],
    *,
    extra_info: dict[str, Any] | None = None,
) -> GuardrailResult:
    """Build a moderation result from category flags.

    Args:
        config: Moderation configuration specifying which categories to enforce.
        categories: Boolean flags keyed by moderation category name.
        extra_info: Optional additional fields to include in the result info.

    Returns:
        GuardrailResult that trips when any requested category is flagged.
    """
    flagged_categories = []
    category_details = {}

    for cat in config.categories:
        cat_value = cat.value
        if categories.get(cat_value, False):
            flagged_categories.append(cat_value)
        category_details[cat_value] = categories.get(cat_value, False)

    info: dict[str, Any] = {
        "guardrail_name": "Moderation",
        "flagged_categories": flagged_categories,
        "categories_checked": config.categories,
        "category_details": category_details,
    }
    if extra_info:
        info.update(extra_info)

    return GuardrailResult(
        tripwire_triggered=bool(flagged_categories),
        info=info,
    )


async def _moderate_with_openai_api(ctx: Any, data: str, config: ModerationCfg) -> GuardrailResult:
    """Run moderation through the OpenAI Moderation API.

    Args:
        ctx: Guardrail runtime context that may contain a provider client.
        data: Text to analyze.
        config: Moderation configuration.

    Returns:
        GuardrailResult from the hosted moderation categories.
    """
    # Try context client first (if provided), fall back on 404
    client = getattr(ctx, "guardrail_llm", None) if ctx is not None else None

    if client is not None:
        # Determine if client is async or sync
        is_async = isinstance(client, AsyncOpenAI)

        try:
            if is_async:
                resp = await _call_moderation_api_async(client, data)
            else:
                # Sync client - run in thread pool to avoid blocking event loop
                resp = await asyncio.to_thread(_call_moderation_api_sync, client, data)
        except NotFoundError:
            # Moderation endpoint doesn't exist (e.g., Azure, third-party)
            # Fall back to OpenAI client with OPENAI_API_KEY env var
            logger.debug("Moderation endpoint not available on context client, falling back to OpenAI")
            if is_async:
                client = _get_moderation_client()
                resp = await _call_moderation_api_async(client, data)
            else:
                resp = await asyncio.to_thread(_call_fallback_moderation_sync, data)
    else:
        # No context client - use fallback OpenAI client
        client = _get_moderation_client()
        resp = await _call_moderation_api_async(client, data)
    results = resp.results or []
    if not results:
        return GuardrailResult(
            tripwire_triggered=False,
            info={"error": "No moderation results returned"},
        )

    outcome = results[0].model_dump()
    return _result_from_categories(config, outcome["categories"])


async def _moderate_with_llm(ctx: Any, data: str, config: ModerationCfg) -> GuardrailResult:
    """Run moderation through an OpenAI-compatible chat model.

    Args:
        ctx: Guardrail runtime context containing the chat client.
        data: Text to analyze.
        config: Moderation configuration with provider set to "llm".

    Returns:
        GuardrailResult using the same category fields as the OpenAI path.

    Raises:
        ValueError: If the runtime context does not provide a chat client, the
            model returns an empty classification, or the classification JSON is invalid.
        Exception: For provider errors. Failures propagate so callers keep the
            existing Moderation fail-closed behavior.
    """
    client = getattr(ctx, "guardrail_llm", None) if ctx is not None else None
    if client is None:
        raise ValueError('LLM moderation requires a guardrail LLM client when provider is "llm"')
    if config.model is None:
        raise ValueError('model is required when provider is "llm"')

    response = await _request_chat_completion(
        client=client,
        messages=[
            {"role": "system", "content": _LLM_MODERATION_PROMPT},
            {"role": "user", "content": data},
        ],
        model=config.model,
        response_format=OutputSchema(LLMModerationOutput).get_completions_format(),
    )
    token_usage = extract_token_usage(response)
    content = response.choices[0].message.content
    if not content:
        raise ValueError("LLM returned an empty classification response")

    analysis = _parse_classification(_strip_json_code_fence(content))
    return _result_from_categories(
        config,
        analysis.categories.model_dump(by_alias=True),
        extra_info={
            "confidence": analysis.confidence,
            "token_usage": token_usage_to_dict(token_usage),
        },
    )


def _contains_control_characters(value: str) -> bool:
    """Return True when a config value contains HTTP header or URL control characters."""
    return any(ord(char) < 32 or ord(char) == 127 for char in value)


def _validate_api_endpoint(endpoint: str) -> str:
    """Return a stripped HTTP(S) moderation endpoint or reject unsafe values.

    Args:
        endpoint: Configured third-party moderation URL.

    Returns:
        The stripped endpoint URL.

    Raises:
        ValueError: If the URL is missing a host, uses a non-HTTP scheme,
            embeds credentials, or contains control characters.
    """
    stripped = endpoint.strip()
    if _contains_control_characters(stripped):
        raise ValueError('endpoint must be an http or https URL when provider is "api"')
    parsed = urlparse(stripped)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError('endpoint must be an http or https URL when provider is "api"')
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("endpoint must not include credentials")
    return stripped


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects so moderation requests stay on the configured endpoint."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        """Reject every redirect attempt."""
        _ = (req, fp, code, msg, headers, newurl)
        raise ValueError("Moderation API redirects are not supported")


def _parse_classification(payload: str) -> ModerationClassification:
    """Validate a classification payload without retaining invalid content.

    Args:
        payload: Raw JSON returned by an LLM or third-party moderation API.

    Returns:
        The validated classification object.

    Raises:
        ValueError: If the payload does not match ``ModerationClassification``.
    """
    try:
        return ModerationClassification.model_validate_json(payload)
    except ValidationError:
        # Raise outside the handler so the provider payload is absent from __context__.
        pass
    raise ValueError("Moderation response validation failed")


def _post_moderation_api(endpoint: str, payload: dict[str, Any], api_key: str | None) -> str:
    """POST the fixed moderation request and return the raw response body.

    Args:
        endpoint: Configured third-party moderation URL.
        payload: Request body matching ``ModerationAPIRequest``.
        api_key: Optional bearer token.

    Returns:
        Response body decoded as UTF-8 text.

    Raises:
        ValueError: If the request fails, redirects, or exceeds the size limit.
    """
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler)
    redirect_rejected = False
    transport_failed = False
    body = b""
    try:
        with opener.open(request, timeout=_MODERATION_API_TIMEOUT_SECONDS) as response:
            body = cast("bytes", response.read(_MODERATION_API_MAX_RESPONSE_BYTES + 1))
    except ValueError as exc:
        if str(exc) == "Moderation API redirects are not supported":
            redirect_rejected = True
        else:
            transport_failed = True
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
        transport_failed = True
    if redirect_rejected:
        raise ValueError("Moderation API redirects are not supported")
    if transport_failed:
        raise ValueError("Moderation API request failed")
    if len(body) > _MODERATION_API_MAX_RESPONSE_BYTES:
        raise ValueError("Moderation API response exceeded size limit")
    decoded: str | None = None
    try:
        decoded = body.decode("utf-8")
    except UnicodeDecodeError:
        decoded = None
    if decoded is None:
        raise ValueError("Moderation response validation failed")
    return decoded


async def _moderate_with_api(data: str, config: ModerationCfg) -> GuardrailResult:
    """Run moderation through a third-party HTTP API that follows the fixed schema.

    Args:
        data: Text to analyze.
        config: Moderation configuration with provider set to "api".

    Returns:
        GuardrailResult using the same category fields as the OpenAI path.

    Raises:
        ValueError: If the endpoint is missing or the response is invalid.
    """
    if config.endpoint is None:
        raise ValueError('endpoint is required when provider is "api"')

    request_body = ModerationAPIRequest(input=data, categories=config.categories).model_dump(mode="json")
    raw_response = await asyncio.to_thread(_post_moderation_api, config.endpoint, request_body, config.api_key)
    analysis = _parse_classification(raw_response)
    return _result_from_categories(
        config,
        analysis.categories.model_dump(by_alias=True),
        extra_info={"confidence": analysis.confidence},
    )


async def moderation(
    ctx: Any,
    data: str,
    config: ModerationCfg,
) -> GuardrailResult:
    """Guardrail check_fn to flag disallowed content categories.

    By default, calls the OpenAI moderation endpoint on input text and flags if
    any of the configured categories are detected. When ``provider`` is ``"llm"``,
    classifies the same categories with the configured chat model. When
    ``provider`` is ``"api"``, posts the fixed request schema to ``endpoint`` and
    requires the fixed classification response schema.

    Args:
        ctx (GuardrailLLMContextProto): Guardrail runtime context.
        data (str): User or model text to analyze.
        config (ModerationCfg): Moderation config specifying categories to flag.

    Returns:
        GuardrailResult: Indicates if tripwire was triggered, and details of flagged categories.
    """
    if config.provider == "llm":
        return await _moderate_with_llm(ctx, data, config)
    if config.provider == "api":
        return await _moderate_with_api(data, config)
    return await _moderate_with_openai_api(ctx, data, config)


default_spec_registry.register(
    name="Moderation",
    check_fn=moderation,
    description="Flags text containing disallowed content categories.",
    media_type="text/plain",
    metadata=GuardrailSpecMetadata(engine="API"),
)
