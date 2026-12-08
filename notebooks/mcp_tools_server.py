"""A small MCP server that exposes three tools: get_weather, add and multiply.

An MCP server is a separate program that offers tools over a standard protocol. Any MCP client
(the LangGraph chatbot in langgraph_mcp_chatbot.ipynb, Claude Desktop, ...) can list and call them.

Run it by hand to check that it starts (it waits for a client on stdin, stop it with Ctrl+C):
    uv run python notebooks/mcp_tools_server.py
"""

import logging

import httpx
from mcp.server.mcpserver import MCPServer

logging.getLogger("httpx").setLevel(logging.WARNING)   # keep per-request log lines out of the client's output

mcp = MCPServer("weather-and-math")

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers",
    95: "thunderstorm",
}


@mcp.tool()
def get_weather(city: str) -> str:
    """Get the current weather (temperature in C, sky, humidity, wind) for a city, e.g. "Paris"."""
    try:
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}, timeout=15
        ).json()
        places = geo.get("results")
        if not places:
            return f"Could not find a city called {city!r}."
        place = places[0]
        now = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            },
            timeout=15,
        ).json()["current"]
    except httpx.HTTPError as exc:
        return f"Weather service unavailable: {exc}"
    sky = WEATHER_CODES.get(now["weather_code"], f"code {now['weather_code']}")
    return (
        f"{place['name']}, {place.get('country', '')}: {sky}, {now['temperature_2m']} C, "
        f"humidity {now['relative_humidity_2m']}%, wind {now['wind_speed_10m']} km/h."
    )


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


if __name__ == "__main__":
    mcp.run(transport="stdio")   # stdio: the client starts this program and talks to it over stdin/stdout
