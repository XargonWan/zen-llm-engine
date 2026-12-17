# DEVELOPERS.md — Adding New Engines to Zen LLM Engine

This guide explains how to add a new LLM web interface as an engine.
Engines are discovered automatically from the `engines/` directory — **no
code changes to the core are required.**

---

## Quick start

1. Copy the template or write a new JSON file:
   ```
   engines/my_service.json
   ```
2. Start (or reload) the service. The new engine will appear automatically in:
   - `GET /api/engines`
   - `GET /models`
   - The **Engines** panel in the web UI
   - The engine dropdown in the **Send Prompt** panel

3. To reload without restarting, click **⟳ Reload** in the UI or call:
   ```
   POST /api/engines/reload
   ```

---

## Choose: JSON or Python?

| Scenario | Use |
|----------|-----|
| Standard chat interface (type → click send → read response) | **JSON** |
| Multi-step auth (CAPTCHA, OTP, OAuth redirect) | **Python** |
| Custom model switching via DOM interaction | **Python** |
| Non-standard send flow (e.g. file upload, voice) | **Python** |
| Everything else | **JSON** (always try JSON first) |

---

## Option A — JSON engine (recommended)

Create a file `engines/<name>.json` with the schema below.
Only `name` and `service_url` are required; everything else is optional.

```json
{
  "name": "my_service",
  "display_name": "My LLM Service",
  "aliases": ["my_service", "mls"],
  "service_url": "https://chat.example.com",
  "default_model": "ultra",
  "models": {
    "ultra":   100000,
    "default":  50000,
    "unlogged": 10000
  },
  "selectors": {
    "prompt_area":   ["div[contenteditable='true']", "textarea"],
    "send_button":   ["button[type='submit']", "button[aria-label*='Send']"],
    "response_area": [".assistant-message", "div.markdown"],
    "stop":          ["button[aria-label*='Stop']"]
  },
  "login_detection": {
    "url_prefix":                 "https://chat.example.com",
    "url_deny_keywords":          ["login", "signin", "auth"],
    "login_button_xpath":         "//button[contains(normalize-space(.), 'Sign in')]",
    "authenticated_css_selectors": ["#chat-container", ".user-avatar"]
  }
}
```

### Field reference

#### Top level

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | **yes** | Unique lowercase identifier (used in API paths). |
| `service_url` | string | **yes** | URL of the chat interface. |
| `display_name` | string | no | Human-readable name shown in the UI. |
| `aliases` | string[] | no | Alternative names for `GET /engine/<alias>/prompt`. |
| `default_model` | string | no | Model slug used when logged in. Should also appear in `models`. |
| `allow_unlogged` | boolean | no | If true and `models` includes `unlogged`, `get_current_model()` returns `unlogged` when not logged in. |
| `fresh_chat_per_request` | boolean | no | Default `false`. `true` = open a new conversation for every request instead of reusing the page already on `service_url`. The API is stateless (each request carries the whole context, flattened into one prompt), so an engine whose UI keeps one growing conversation fills its context window after a few turns and then rejects every prompt: set it for such engines (`gemini`, `chatgpt`). Costs one page load (about 3-4 s) per request. |
| `context_full` | object | no | The banner a long conversation ends with and the button that leaves it: `{"banner_text": [...], "button_text": [...]}`, both case-insensitive substrings of what the page shows. Before sending, a request looks for the banner in an `aside` / `role=status` / `role=alert` / `role=dialog` element; if it is there it presses the button whose label matches, and if the banner does not go away (or no button matches) it opens a fresh chat by navigating to `service_url`. A safety net for engines that reuse a conversation. |
| `refusal_markers` | string[] | no | Refusal ward. Extra openings of this service's canned refusals, **added to** the list every engine already inherits from `core/refusal_markers.json` (the shared place to add a marker that applies to all engines). A reply that STARTS with a marker (case-insensitive, leading quotes/`*`/`_` ignored) and is at most `refusal_max_chars` long is retried on a fresh chat. The match is data, never code: `core/` names no engine. |
| `refusal_inherit_common` | boolean | no | Default `true`. `false` = ignore `core/refusal_markers.json` and use only this engine's own `refusal_markers` (none = ward off). |
| `refusal_max_chars` | integer | no | Longest reply (characters) that still counts as a refusal. Default `600`; a long, real answer that merely opens with a marker is never retried. |
| `refusal_retries` | integer | no | Extra fresh-chat attempts per refused request, separate from the loop's browser-failure budget. Default `2`; `0` turns the ward off. After the last one the refusal text is returned unchanged. |

#### `models`

A JSON object mapping model slugs to **max prompt character limits**.

```json
"models": {
  "gpt-4o":  60000,
  "unlogged": 20000,
  "default":  51000
}
```

The special slug `"unlogged"` is returned by `get_current_model()` when the
browser is not authenticated. The special slug `"default"` is used as a
fallback when the active model name is not in the map.

#### `selectors`

CSS selector lists, tried in order. The engine stops at the first one that
matches a clickable element.

| Key | What it targets |
|-----|----------------|
| `prompt_area` | The chat input field (textarea or contenteditable div). |
| `send_button` | The button that submits the prompt. |
| `response_area` | The container(s) of the assistant's replies. |
| `stop` | The button that cancels an in-progress generation. |
| `response_raw_view` | Optional object `{present, read, switch}` (each a list of selectors). For a UI that renders a pure-JSON reply as a widget (Gemini: a Tree/Code viewer) whose visible text is the widget chrome. `present` = the widget, `read` = the element holding the raw reply, `switch` = the control that reveals it. The engine reads `read` inside the nearest ancestor of the last widget, clicking `switch` only when it is empty. |

**Tips for finding selectors:**
- Open the site in Chrome DevTools → Inspect element → right-click → Copy → Copy selector.
- Prefer `data-testid` or `aria-label` attributes — they are more stable than class names.
- Add multiple fallback selectors from most specific to least specific.

#### `media_support`

Optional media support rules for engines that can upload or paste images, audio, or documents.
Each supported media type is a key mapping to an object with optional limits and model filters.

```json
"media_support": {
  "image": {
    "limits": {"unlogged": 0, "base": 3, "paid": -1},
    "supported_models": ["default", "all"]
  },
  "audio": {
    "limits": {"unlogged": 0, "base": -1, "paid": -1},
    "supported_models": ["not-unlogged"]
  }
}
```

Supported keys in each media entry:

- `limits` — per-tier upload limits. Use `-1` for unlimited; a tier limit of `0` means the engine should still attempt the upload flow before failing.
- `supported_models` — optional model whitelist. Special values:
  - `"all"` — all models are considered supported.
  - `"not-unlogged"` — any logged-in model is considered supported, but `unlogged` is not.
  - normal model slugs like `"default"`, `"gpt-4o"`, or `"unlogged"`.

If `supported_models` is present, the engine will still attempt the upload flow even when
the current model is not listed; this is a hint to developers, not a hard reject.
Only explicit limits or missing media type entries are treated as hard failures.

#### `login_detection`

Controls how the engine decides whether the browser session is logged in.
Detection runs in this order and stops at the first match:

| Step | Key | Effect |
|------|-----|--------|
| 1 | `url_prefix` | Navigate to this URL if `driver.current_url` does not start with it. |
| 2 | `url_deny_keywords` | If any keyword is found in the current URL → **not logged in**. |
| 3 | `login_button_css` / `login_button_xpath` | If any visible element matches → **not logged in**. |
| 4 | `authenticated_css_selectors` | If any listed element is visible → **logged in**. |
| 5 | *(fallback)* | Assume logged in when none of the above triggered. **Logged as a warning** (once per streak): it means the selectors matched nothing. |

All keys are optional. Omit the whole `login_detection` block for
public / no-auth services.

**`login_button_css` is also the opt-in for fail-fast.** It is a list of CSS
selectors for elements that mean "signed out" (e.g. `a[aria-label='Sign in']`),
evaluated in a single JS round-trip. When a generation attempt fails *and* one of
them is visible on the service page, the engine raises `LoginRequiredError`
instead of resetting the browser and retrying, and the circuit breaker opens with
`reason: "login"` (see README, "Health, circuit breaker and manual sign-in").
Engines that set `allow_unlogged` get one extra attempt first, because a guest
session can work. The legacy `login_button_xpath` is **not** used for this: the
existing XPath rules are broad (one matches any `data-slot='button'`) and would
disable healthy engines. Use precise selectors: a false positive stops the engine.

#### `intervention_detection`

Opt-in handling of a check that only a person is meant to pass ("verify you are
human"). When a generation attempt fails *and* a `human_check_css` marker is visible,
the engine first makes **one** automatic click on the widget; if the check is gone
it retries the request, otherwise it raises `ManualInterventionRequired` without
retrying or resetting the browser (the operator has to click on that very page).

| Key | Effect |
|-----|--------|
| `human_check_css` | List of selectors; any visible one means a human check is showing. |
| `human_check_click_css` | Selector of the widget's box to click once (optional; without it no click is tried). |
| `human_check_click_offset_x` | Pixels from the box's left edge where the click lands, at mid height (default `30`, where a checkbox sits). |
| `human_check_settle_seconds` | How long to wait for the check to clear after the click (default `12`). |

The circuit breaker opens with `reason: "manual"` (never half-opened by a cooldown;
the passive watcher closes it once the marker is gone). The API then answers with a
**normal 200 completion** (SSE when `stream` is set) whose text is the notice
*"⚠️ Il modello {engine} richiede intervento manuale…"* and a `manual_intervention: true`
field, so the caller forwards it to the user. Override the text with
`ZEN_MANUAL_INTERVENTION_MESSAGE` (`{engine}` is the display name).

---

## Option B — Python engine

Use this when the site needs custom logic.

1. Copy `engines/_example_custom.py.dist` to `engines/my_engine.py`.
2. Fill in the required class attributes and implement `_ensure_logged_in()`.
3. Override additional base-class methods only if needed.

### Required class attributes

```python
class MyEngine(ZendriverLLMBase):
    ENGINE_NAME         = "my_engine"        # unique ID
    ENGINE_ALIASES      = ["my_engine"]      # alternate names
    ENGINE_DISPLAY_NAME = "My Engine"        # UI label
    ENGINE_SERVICE_URL  = "https://…"        # home URL
    ENGINE_MODELS       = {"default": 10000} # name → char limit
    ENGINE_DEFAULT_MODEL = "default"
```

The engine manager discovers your class automatically via `ENGINE_NAME`.

### Files starting with `_` are ignored

Files named `_something.py` or `_something.json` are **never** loaded.
Use this convention for:
- Template files (like `_example_custom.py.dist`)
- Disabled engines
- Work-in-progress files

---

## Testing your engine

1. Drop your file into `engines/`.
2. Call `POST /api/engines/reload` (or restart the service).
3. Verify it appears in `GET /api/engines`.
4. Trigger a login: `POST /login/<name>`
5. Send a prompt: `POST /engine/<name>/prompt` with `{"prompt": "Hello"}`

### Minimal curl smoke test

```bash
# 1. Discover engines
curl -s http://localhost:8000/api/engines | python3 -m json.tool

# 2. Check login state
curl -s http://localhost:8000/login/my_service/state

# 3. Send a prompt
curl -s -X POST http://localhost:8000/engine/my_service/prompt \
     -H "Content-Type: application/json" \
     -d '{"prompt": "Hello, world!"}'
```

---

## JSON vs Python feature comparison

| Feature | JSON | Python |
|---------|------|--------|
| URL / selectors / models | ✅ | ✅ |
| Standard login detection | ✅ | ✅ |
| Multi-step auth / CAPTCHA | ❌ | ✅ |
| Custom model switching | ❌ | ✅ |
| Custom response parsing | ❌ | ✅ |
| Requires code changes to core | No | No |
| Hot-reload via API | ✅ | ✅ |

---

## API reference (discovery)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/engines` | GET | List all discovered engines (metadata only, no browser instance created). |
| `/api/engines/reload` | POST | Re-scan `engines/` and update the registry. Returns new engine list. |
| `/api/status` | GET | Engine breaker/queue/login state and process vitals. Never blocks on the browser. |
| `/api/health` | GET | Same body; HTTP 503 when any engine is `down` (breaker open). |
| `/api/engines/{name}/recover` | POST | Close an engine's circuit breaker. |
| `/engine/{name}/prompt` | POST | Send a prompt to any engine by name or alias. Body: `{"prompt": "..."}`. |
| `/models` | GET | Legacy endpoint — same data as `/api/engines` in a different shape. |

---

## Contribution checklist

- [ ] File is named `engines/<slug>.json` or `engines/<slug>.py` (no spaces, lowercase).
- [ ] `name` / `ENGINE_NAME` matches the filename slug.
- [ ] At least one selector in each `selectors.*` list.
- [ ] `"unlogged"` model entry present in `models` and `"allow_unlogged": true` if the site allows unauthenticated use.
- [ ] If the service sometimes refuses at random (a web LLM's safety layer): the shared openings in `core/refusal_markers.json` already apply; add only service-specific ones to `refusal_markers` (see the table) instead of adding code.
- [ ] Tested with `POST /api/engines/reload` and a real prompt (or mock test).
- [ ] PR description mentions which site was tested and Chromium version used.
