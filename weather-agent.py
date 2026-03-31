"""
agent.py

A minimal weather agent using an OpenAI-compatible LLM.

Usage:
    python agent.py                                 # interactive location prompt
    python agent.py "San Francisco, California"     # location as CLI arg
    python agent.py "37.78, -122.42"                # lat/lon CLI arg
    python agent.py "94102"                         # zip code works too
    python agent.py "94102" --no-debug              # suppress debug output
"""

import os
import sys
import json
import textwrap
from dotenv import load_dotenv
from openai import OpenAI

from tools.weather import get_current_weather, validate_location, TOOL_SCHEMA

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL")

if not api_key or not base_url or not model:
    sys.exit("Missing LLM config. Copy .env.example to .env and fill in the values.")

client = OpenAI(api_key=api_key, base_url=base_url)

TOOLS = {"get_current_weather": get_current_weather}
ALL_TOOL_SCHEMAS = [TOOL_SCHEMA]

# Set to True to print the full agent trace (outgoing messages, tool schemas,
# token usage, raw response content). Set to False for a clean step summary.
# Override from the command line with --debug or --no-debug.
DEBUG = True

SYSTEM_PROMPT = """You are a helpful weather assistant.
When the user asks about weather, use the get_current_weather tool to fetch
live data before answering. Present the result in a friendly, readable summary.
Always mention the location name and local time from the tool response so the
user knows exactly what data they're seeing."""


# ---------------------------------------------------------------------------
# Debug printer — all trace output goes through here so it's easy to silence
# ---------------------------------------------------------------------------

DIVIDER = "─" * 60
DIVIDER_THIN = "╌" * 60


def dbg(text: str = ""):
    if DEBUG:
        print(text)


def step(text: str):
    """Always-visible single-line progress message used when DEBUG is False."""
    if not DEBUG:
        print(f"  {text}")


def dbg_section(title: str):
    dbg(f"\n{DIVIDER}")
    dbg(f"  {title}")
    dbg(DIVIDER)


def dbg_subsection(title: str):
    dbg(f"\n  {title}")
    dbg(f"  {DIVIDER_THIN}")


def dbg_json(label: str, data, indent: int = 4):
    """Pretty-print a dict/list with a label, indented under the trace."""
    formatted = json.dumps(data, indent=2)
    indented = textwrap.indent(formatted, " " * indent)
    dbg(f"  {label}:\n{indented}")


def dbg_message(msg):
    """
    Print a single message from the conversation history in a readable way.
    Handles text content, tool_calls, and tool results.
    """
    role = msg.get("role", "?").upper()

    # Tool result messages
    if role == "TOOL":
        payload = msg.get("content", "")
        try:
            payload = json.dumps(json.loads(payload), indent=2)
        except (json.JSONDecodeError, TypeError):
            pass
        dbg(f"    [{role}  id={msg.get('tool_call_id', '')[:12]}...]")
        for line in payload.splitlines():
            dbg(f"      {line}")
        return

    # All other roles: SYSTEM, USER, ASSISTANT
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []

    if tool_calls:
        # Assistant requesting a tool call — print that instead of (empty) content
        for tc in tool_calls:
            if hasattr(tc, "function"):             # OpenAI response object
                tc_name = tc.function.name
                tc_args = tc.function.arguments
                tc_id = tc.id[:12]
            else:                                   # plain dict stored in history
                tc_name = tc["function"]["name"]
                tc_args = tc["function"]["arguments"]
                tc_id = tc["id"][:12]
            dbg(f"    [{role}  TOOL_CALL  id={tc_id}...]  {tc_name}({tc_args})")
    elif content:
        dbg(f"    [{role}]  {content[:200]}{'...' if len(content) > 200 else ''}")
    else:
        dbg(f"    [{role}]  (empty)")


def dbg_usage(usage):
    """
    Print token usage from a response. Handles both standard fields and the
    provider-specific cache hit/miss fields your API exposes.
    """
    if usage is None:
        dbg("  tokens: (no usage data in response)")
        return

    # Standard OpenAI fields
    prompt_tokens = getattr(usage, "prompt_tokens",     None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens",      None)

    # Provider-specific cache fields — present on some APIs, absent on others
    # Accessing them via getattr(usage, ...) avoids AttributeError on APIs
    # that don't include them.
    cache_hit = getattr(usage, "prompt_cache_hit_tokens",  None)
    cache_miss = getattr(usage, "prompt_cache_miss_tokens", None)

    # Some providers nest these under prompt_tokens_details instead
    details = getattr(usage, "prompt_tokens_details", None)
    if details and cache_hit is None:
        cache_hit = getattr(details, "cached_tokens", None)

    dbg(f"  tokens →  prompt: {prompt_tokens}  |  completion: {completion_tokens}  |  total: {total_tokens}")

    if cache_hit is not None or cache_miss is not None:
        hit_str = str(cache_hit) if cache_hit is not None else "n/a"
        miss_str = str(cache_miss) if cache_miss is not None else "n/a"
        dbg(f"            cache hit: {hit_str}  |  cache miss: {miss_str}")

        if cache_hit is not None and prompt_tokens:
            pct = (cache_hit / prompt_tokens) * 100
            dbg(f"            cache hit rate: {pct:.1f}% of prompt tokens were cached")


# ---------------------------------------------------------------------------
# Location input loop
# ---------------------------------------------------------------------------

def prompt_for_location() -> str:
    """
    Ask the user for a location, validate it against WeatherAPI's search
    endpoint, and return the canonical name. Loops until a valid location
    is provided or the user quits.
    """
    print("\nEnter a location for the weather report.")
    print("Accepts: city name, US zip code, lat/lon, or 'auto:ip'")
    print("Type 'quit' or 'q' to exit.\n")

    while True:
        try:
            raw = input("Location: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            sys.exit(0)

        if not raw:
            print("  Please enter a location.\n")
            continue

        if raw.lower() in ("quit", "q", "exit"):
            print("Exiting.")
            sys.exit(0)

        print(f"  Validating '{raw}'...", end=" ", flush=True)
        ok, result = validate_location(raw)

        if ok:
            print(f"✓  Resolved to: {result}\n")
            return result
        else:
            print(f"✗\n  {result}\n  Try again.\n")


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def run_agent(location: str, max_iterations: int = 5) -> str:
    user_message = f"What is the current weather in {location}?"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_message},
    ]

    dbg_section("AGENT START")
    dbg(f"  location  : {location}")
    dbg(f"  model     : {model}")
    dbg(f"  base_url  : {base_url}")
    dbg(f"  user msg  : {user_message}")
    step(f"Requesting WeatherAPI info for {location}")

    for iteration in range(max_iterations):
        dbg_section(f"LOOP ITERATION {iteration + 1} / {max_iterations}")

        # ── What we're sending ─────────────────────────────────────────────
        dbg_subsection(f"OUTGOING MESSAGES  ({len(messages)} total)")
        for i, msg in enumerate(messages):
            dbg(f"\n  msg[{i}]")
            dbg_message(msg)

        dbg_subsection("TOOL SCHEMAS SENT")
        dbg_json("tools", ALL_TOOL_SCHEMAS)

        # ── API call ───────────────────────────────────────────────────────
        dbg_subsection("CALLING LLM API")
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=ALL_TOOL_SCHEMAS,
            tool_choice="auto",
        )

        # ── Raw response summary ───────────────────────────────────────────
        finish_reason = response.choices[0].finish_reason
        message = response.choices[0].message

        dbg_subsection("RESPONSE RECEIVED")
        dbg(f"  finish_reason : {finish_reason}")
        dbg(f"  model used    : {response.model}")
        dbg(f"  response id   : {response.id}")

        dbg_subsection("TOKEN USAGE")
        dbg_usage(response.usage)

        dbg_subsection("RESPONSE MESSAGE CONTENT")
        if message.content:
            dbg(f"  text: {message.content[:300]}{'...' if len(message.content) > 300 else ''}")
        if message.tool_calls:
            for tc in message.tool_calls:
                dbg(f"  tool_call:")
                dbg(f"    id       : {tc.id}")
                dbg(f"    function : {tc.function.name}")
                dbg(f"    args     : {tc.function.arguments}")

        # ── Route on finish_reason ─────────────────────────────────────────
        if finish_reason == "stop":
            dbg_section("AGENT DONE — final answer below")
            return message.content

        if finish_reason == "tool_calls":
            # Convert the Pydantic ChatCompletionMessage object to a plain dict
            # before storing it in history. On the next iteration we loop over
            # messages and call msg.get(...) — that works on dicts but raises
            # AttributeError on Pydantic models.
            assistant_msg = {
                "role":       message.role,
                "content":    message.content,
                "tool_calls": [
                    {
                        "id":       tc.id,
                        "type":     "function",
                        "function": {
                            "name":      tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in message.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)

                dbg_subsection(f"DISPATCHING TOOL: {fn_name}")
                dbg_json("args", fn_args)

                result = TOOLS[fn_name](**fn_args) if fn_name in TOOLS else {"error": f"Unknown tool: {fn_name}"}

                dbg_subsection("TOOL RESULT")
                dbg_json("result", result)

                step(f"Sending WeatherAPI info to LLM")

                # Append tool result to history
                tool_result_msg = {
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "content":      json.dumps(result),
                }
                messages.append(tool_result_msg)

            dbg(f"\n  Conversation now has {len(messages)} messages — looping back to LLM.")
            continue

        dbg(f"\n  Unexpected finish_reason: {finish_reason} — stopping.")
        break

    return "Sorry, I wasn't able to complete that request (hit iteration limit)."


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_weather_report(location: str):
    answer = run_agent(location)
    print("\n" + "═" * 60)
    print("  WEATHER REPORT")
    print("═" * 60 + "\n")
    print(answer)
    print("═" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Weather agent")
    parser.add_argument("location", nargs="?", help="Location to get weather for")
    parser.add_argument("--debug",    dest="debug", action="store_true",  default=None)
    parser.add_argument("--no-debug", dest="debug", action="store_false")
    args = parser.parse_args()

    # CLI flag overrides the in-script default; absence of flag leaves it as-is
    if args.debug is not None:
        DEBUG = args.debug

    if args.location:
        # Location passed as CLI argument — validate it before running
        raw_location = args.location
        print(f"Validating location from argument: '{raw_location}'...", end=" ", flush=True)
        location_ok, location_result = validate_location(raw_location)
        if location_ok:
            print(f"✓  {location_result}")
            print_weather_report(location_result)
        else:
            print(f"✗\n{location_result}")
            sys.exit(1)
    else:
        # Interactive mode — loop until valid input and repeat
        location_input = prompt_for_location()
        print_weather_report(location_input)
