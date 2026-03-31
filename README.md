# weather-agent

A minimal Python agent built as a **learning project** for understanding how LLM tool calling and basic agent loops work. You give it a location, it asks an OpenAI-compatible language model for the weather, the model decides to call a tool, the tool fetches live data from WeatherAPI, and the result is fed back to the model to produce a natural language summary.

The project is intentionally small and un-abstracted — no agent framework, no magic. Every step of the loop is written out explicitly so you can read the code and see exactly what is happening at each stage.

### What you can learn from this

**Tool schemas** — `tools/weather.py` defines `TOOL_SCHEMA`, a JSON Schema object that describes the `get_current_weather` function to the model. Reading it alongside the API docs shows you how to translate a real API into a schema the model can reason about, and how the description fields directly influence what arguments the model chooses to pass.

**The tool call cycle** — the agent loop in `weather-agent.py` shows the complete request/response cycle: how `tool_choice="auto"` lets the model decide when to call a tool, what `finish_reason: tool_calls` looks like in the response, how the model's tool call request and your tool result are both appended to the conversation as new messages, and why the model needs to see its own prior request when you send the result back.

**Conversation state** — there is no memory between LLM API calls. The `messages` list is the entire state of the conversation, rebuilt and resent in full on every iteration. Watching the message count grow from 2 → 4 between loop iterations makes this concrete.

**Token usage and caching** — the trace prints prompt tokens, completion tokens, and cache hit/miss figures at each step. You can observe how the prompt token count grows as the conversation history grows, and how the system prompt tokens are often served from cache on the second call because the provider has already processed them.

**Type handling** — the OpenAI SDK returns Pydantic model objects, not plain dicts. The code explicitly converts the assistant message to a dict before storing it in history, which is a practical detail that trips up most first implementations.

### Trace output

At the top of `weather-agent.py` is a `DEBUG` flag:

```python
DEBUG = True   # full trace
DEBUG = False  # simple step summary
```

When `True`, the full trace is printed — every outgoing message, tool schema, raw response, and token usage breakdown. This is the learning mode.

When `False`, only a compact step summary is shown:

```
  Requesting WeatherAPI info for San Francisco, California, United States of America
  Sending WeatherAPI info to LLM
```

The final weather report is printed in both modes.

The flag can also be set per-run from the command line, overriding whatever
is set in the script:

    python weather-agent.py --debug       # force full trace
    python weather-agent.py --no-debug    # force simple output

If neither flag is passed, the value of DEBUG in weather-agent.py is used.

---

## How it works

```
You → weather-agent.py → LLM (OpenAI-compatible API)
                          ↓  finish_reason: tool_calls
                   tools/weather.py → WeatherAPI /current.json
                          ↓  tool result appended to messages
                     LLM (second call)
                          ↓  finish_reason: stop
                     Final answer printed
```

1. `weather-agent.py` validates the location via WeatherAPI's `/search.json` endpoint before the agent loop starts — gibberish is rejected before any LLM tokens are spent.
2. The agent loop sends the conversation (system prompt + user message) to the model along with a tool schema describing `get_current_weather`.
3. The model responds with `finish_reason: tool_calls`, specifying the location argument it wants to use.
4. `tools/weather.py` calls WeatherAPI's `/current.json` endpoint and returns a trimmed dict of weather fields.
5. The tool result is appended to the conversation as a `tool` role message and sent back to the model.
6. The model produces a final natural language summary (`finish_reason: stop`).

Typical run completes in **2 loop iterations** and **2 LLM API calls**.

---

## Requirements

- **Python** 3.10 or higher (for `tuple[bool, str]` type hint syntax)
- **WeatherAPI key** — free tier is sufficient. Sign up at [weatherapi.com](https://www.weatherapi.com/signup.aspx)
- **OpenAI-compatible API key** — any provider that supports the `/v1/chat/completions` endpoint with `tools` (OpenAI, Together, Mistral, a local Ollama instance, etc.)

---

## Installation

### 1. Install Python
Download and install Python 3.10+ from [python.org](https://www.python.org/downloads/).

### 2. Clone the repository
```bash
git clone https://github.com/your-username/weather-agent.git
cd weather-agent
```

### 3. Create and activate a virtual environment
```bash
# Create
python -m venv .venv

# Activate — macOS / Linux
source .venv/bin/activate

# Activate — Windows
.venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure environment files

Copy the example files and fill in your keys:

```bash
cp .env.example .env
cp .env.weatherapi.example .env.weatherapi
```

**`.env`** — your LLM provider credentials:
```env
LLM_API_KEY=your-api-key-here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

**`.env.weatherapi`** — your WeatherAPI key:
```env
WEATHERAPI_KEY=your-weatherapi-key-here
```

> The two `.env` files are kept separate intentionally — the LLM config and the weather API key belong to different services and can be rotated independently.

---

## Running

### Option 1 — CLI argument

Pass a location directly as an argument. The location is validated before the agent starts, and the program exits after printing the result.

```bash
python weather-agent.py "San Francisco, California"
python weather-agent.py "san francisco"
python weather-agent.py "94102" --debug
python weather-agent.py "37.78, -122.42" --no-debug
```

### Option 2 — Interactive mode

Run with no arguments to enter an interactive loop. You will be prompted for a location, the weather report is printed, and then you are prompted for another location. Type `quit` or press `Ctrl+C` to exit.

```bash
python weather-agent.py
```

```
Enter a location for the weather report.
Accepts: city name, US zip code, lat/lon, or 'auto:ip'
Type 'quit' or 'q' to exit.

Location: Nashville
  Validating 'Nashville'... ✓  Resolved to: Nashville, Tennessee, United States of America

... (agent trace) ...

════════════════════════════════════════════════════════════
  WEATHER REPORT
════════════════════════════════════════════════════════════
Currently in Nashville, Tennessee (as of 3:45 PM local time),
it's 72°F and partly cloudy...
════════════════════════════════════════════════════════════

Enter a location for the weather report.
Accepts: city name, US zip code, lat/lon, or 'auto:ip'
Type 'quit' or 'q' to exit.

Location: _
```

The location field accepts anything WeatherAPI recognises — city names, US zip codes, UK postcodes, lat/lon pairs, or `auto:ip` to geolocate by your current IP address.

***Built with Claude at the instruction of hargn111***