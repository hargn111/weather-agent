"""
tools/weather.py

Calls the WeatherAPI current weather endpoint.
Loads its own key from .env.weatherapi — separate from the LLM config.

Also exposes validate_location() which hits the /search.json endpoint to
confirm a location string resolves to something real before we send it to
the agent loop.
"""

import os
import requests
from dotenv import load_dotenv
from pathlib import Path

_env_path = Path(__file__).parent.parent / ".env.weatherapi"
load_dotenv(dotenv_path=_env_path)

WEATHERAPI_KEY = os.getenv("WEATHERAPI_KEY")
BASE_URL = "http://api.weatherapi.com/v1"


# ---------------------------------------------------------------------------
# Location validation
# ---------------------------------------------------------------------------

def validate_location(query: str) -> tuple[bool, str]:
    """
    Check whether a location string resolves to at least one known place.

    Uses WeatherAPI's /search.json endpoint — same service, same key, no
    extra signup. Returns (True, canonical_name) on success, or
    (False, error_message) on failure.

    The canonical name is what WeatherAPI matched (e.g. "San Francisco,
    California, United States of America") — we pass this to
    get_current_weather instead of the raw user input so the tool call is
    unambiguous.
    """
    if not WEATHERAPI_KEY:
        return False, "WEATHERAPI_KEY not set in .env.weatherapi"

    try:
        resp = requests.get(
            f"{BASE_URL}/search.json",
            params={"key": WEATHERAPI_KEY, "q": query},
            timeout=8,
        )
        data = resp.json()
    except requests.RequestException as e:
        return False, f"Network error during validation: {e}"

    if isinstance(data, dict) and "error" in data:
        return False, data["error"].get("message", "WeatherAPI error")

    if not isinstance(data, list) or len(data) == 0:
        return False, f"No location found matching '{query}'"

    # Return the first (best) match as a tidy canonical string
    # TODO: Present user with options for multiple matches
    # TODO: Canonicalize elements of data, return list, handle on 'front-end'
    match = data[0]
    canonical = f"{match['name']}, {match['region']}, {match['country']}"
    return True, canonical


# ---------------------------------------------------------------------------
# Current weather fetch
# ---------------------------------------------------------------------------

def get_current_weather(location: str) -> dict:
    """
    Fetch current weather for a location.

    Args:
        location: Anything WeatherAPI accepts — city name, zip code,
                  lat/lon like "37.78, -122.42", or "auto:ip".

    Returns:
        A trimmed dict of the fields we care about, or {"error": "..."}.
    """
    if not WEATHERAPI_KEY:
        return {"error": "WEATHERAPI_KEY not set in .env.weatherapi"}

    try:
        response = requests.get(
            f"{BASE_URL}/current.json",
            params={"key": WEATHERAPI_KEY, "q": location, "aqi": "no"},
            timeout=10,
        )
        data = response.json()
    except requests.RequestException as e:
        return {"error": f"Network error: {e}"}

    if "error" in data:
        return {"error": data["error"].get("message", "Unknown WeatherAPI error")}

    loc = data["location"]
    cur = data["current"]

    return {
        "location":     f"{loc['name']}, {loc['region']}, {loc['country']}",
        "local_time":   loc["localtime"],
        "condition":    cur["condition"]["text"],
        "temp_f":       cur["temp_f"],
        "feelslike_f":  cur["feelslike_f"],
        "humidity_pct": cur["humidity"],
        "wind_mph":     cur["wind_mph"],
        "wind_dir":     cur["wind_dir"],
        "gust_mph":     cur["gust_mph"],
        "precip_in":    cur["precip_in"],
        "cloud_pct":    cur["cloud"],
        "uv_index":     cur["uv"],
        "is_day":       bool(cur["is_day"]),
    }


# ---------------------------------------------------------------------------
# Tool schema (handed to the LLM)
# ---------------------------------------------------------------------------

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": (
            "Get the current weather conditions for a location. "
            "Returns temperature (°F), feels-like, humidity, wind, "
            "precipitation, cloud cover, UV index, and a condition summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": (
                        "The location to get weather for. Accepts city name "
                        "(e.g. 'San Francisco, California'), US zip code (e.g. '94102'), "
                        "latitude/longitude (e.g. '37.78, -122.42'), "
                        "or 'auto:ip' to auto-detect from the caller's IP address."
                    ),
                }
            },
            "required": ["location"],
        },
    },
}
