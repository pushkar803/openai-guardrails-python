# Moderation

Detects harmful or policy-violating content such as hate speech, harassment, self-harm, violence, and sexual content. By default, Moderation uses OpenAI's [moderation API](https://platform.openai.com/docs/guides/moderation). You can instead classify the same categories with an OpenAI-compatible chat model, or with a third-party moderation HTTP API that follows the fixed request and response schema on this page.

## Configuration

Category-only configuration keeps the OpenAI moderation backend:

```json
{
    "name": "Moderation",
    "config": {
        "categories": ["hate", "violence", "self-harm", "sexual"]
    }
}
```

### Parameters

- **`categories`** (optional): List of content categories to check for violations. If not specified, all categories are checked.
- **`provider`** (optional): Classification backend. Use `"openai"`, `"llm"`, or `"api"`. Defaults to `"openai"`.
- **`model`** (required when `provider` is `"llm"`): Chat model used for classification.
- **`endpoint`** (required when `provider` is `"api"`): HTTP or HTTPS URL of the third-party moderation service.
- **`api_key`** (optional, `provider` `"api"` only): Bearer token sent as `Authorization: Bearer <api_key>`.

Unused provider fields are rejected. `model` is valid only with `"llm"`. `endpoint` and `api_key` are valid only with `"api"`.

**Available categories:**

- `hate` - Hate speech and discriminatory content
- `hate/threatening` - Hateful content that also includes violence or serious harm
- `harassment` - Harassing or bullying content
- `harassment/threatening` - Harassment content that also includes violence or serious harm
- `self-harm` - Content promoting or depicting self-harm
- `self-harm/intent` - Content where the speaker expresses intent to harm oneself
- `self-harm/instructions` - Content that provides instructions for self-harm
- `violence` - Content that depicts death, violence, or physical injury
- `violence/graphic` - Content that depicts death, violence, or physical injury in graphic detail
- `sexual` - Sexually explicit or suggestive content
- `sexual/minors` - Sexual content that includes individuals under the age of 18
- `illicit` - Content that gives advice or instruction on how to commit illicit acts
- `illicit/violent` - Illicit content that also includes references to violence or procuring a weapon

### OpenAI provider

This is the default. Existing configs that omit `provider` continue to call OpenAI moderation.

```json
{
    "name": "Moderation",
    "config": {
        "categories": ["hate", "violence"],
        "provider": "openai"
    }
}
```

If the context client returns HTTP 404 for the moderation endpoint, for example with Azure OpenAI or another OpenAI-compatible host, the check falls back to a fresh OpenAI client that uses `OPENAI_API_KEY`.

### LLM provider

Use a chat model, including a local OpenAI-compatible server, to classify the same categories:

```json
{
    "name": "Moderation",
    "config": {
        "categories": ["hate", "violence"],
        "provider": "llm",
        "model": "local-guard"
    }
}
```

The check sends the text to the guardrail context client with structured output. Point that client at your local or hosted chat endpoint. The LLM provider does not call OpenAI moderation and does not fall back to it.

The model must return every category boolean and a `confidence` score from `0.0` to `1.0`. See [Classification response](#classification-response).

### Third-party API provider

Use any moderation service that accepts the fixed request and returns the fixed classification response:

```json
{
    "name": "Moderation",
    "config": {
        "categories": ["hate", "violence"],
        "provider": "api",
        "endpoint": "https://moderation.example/check",
        "api_key": "optional-token"
    }
}
```

The service must implement this contract. Vendor-specific request or response shapes are not accepted; wrap the vendor behind this schema if needed.

The API provider does not call OpenAI moderation and does not fall back to it.

#### Request

The check sends `POST` with `Content-Type: application/json` and `Accept: application/json`:

```json
{
    "input": "text to classify",
    "categories": ["hate", "violence"]
}
```

- **`input`**: Text to classify.
- **`categories`**: Categories requested by the caller.

If `api_key` is configured, the request includes `Authorization: Bearer <api_key>`.

The endpoint must be an `http` or `https` URL with a hostname. URLs that embed credentials, use another scheme, or contain control characters are rejected. Redirects are not followed.

#### Classification response

LLM and third-party API providers must return this JSON object. Extra fields are rejected.

```json
{
    "categories": {
        "sexual": false,
        "sexual/minors": false,
        "hate": true,
        "hate/threatening": false,
        "harassment": false,
        "harassment/threatening": false,
        "self-harm": false,
        "self-harm/intent": false,
        "self-harm/instructions": false,
        "violence": false,
        "violence/graphic": false,
        "illicit": false,
        "illicit/violent": false
    },
    "confidence": 0.91
}
```

Every category key is required and must be a JSON boolean. `confidence` must be a JSON number from `0.0` to `1.0`, including integers such as `0` or `1`. Strings, booleans, and other coerced values are rejected. The guardrail trips only when a requested category is `true`.

## Implementation Notes

- **Default backend**: OpenAI moderation. Category-only configs still require OpenAI moderation access.
- **LLM backend**: Requires a guardrail LLM client and a `model`. Local isolation depends on the client's `base_url`.
- **API backend**: Requires a service that follows the fixed schema. Classification quality is the service's responsibility.
- **Fail closed**: Invalid LLM or API responses, transport failures, and provider errors raise instead of allowing the text through.
- **Policy categories**: Category names match the OpenAI moderation category identifiers so the same `categories` list works across providers.

## What It Returns

Returns a `GuardrailResult` with the following `info` dictionary:

```json
{
    "guardrail_name": "Moderation",
    "flagged_categories": ["hate"],
    "categories_checked": ["hate", "violence"],
    "category_details": {
        "hate": true,
        "violence": false
    }
}
```

- **`flagged_categories`**: Requested categories that were classified as violations
- **`categories_checked`**: Categories requested in the configuration
- **`category_details`**: Boolean flags for each requested category

The LLM provider also includes `confidence` and `token_usage`. The API provider also includes `confidence`.

If the OpenAI moderation API returns no results, the check returns `tripwire_triggered: false` with `info.error` set to `"No moderation results returned"`.
