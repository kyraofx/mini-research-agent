"""The agent's five tools: web_search, news_search, get_weather, convert_currency, fetch_page.

No tool ever raises. Each returns text the model can read, starting with a marker
so the model (and you) can tell the cases apart:

  web_search   RESULTS | NO_RESULTS | SEARCH_FAILED
  news_search  NEWS    | NO_RESULTS | SEARCH_FAILED
  get_weather  WEATHER | CITY_NOT_FOUND | WEATHER_FAILED
  convert_currency  CONVERSION | UNKNOWN_CURRENCY | CURRENCY_FAILED
  fetch_page   PAGE    | PAGE_FAILED
"""

import ipaddress
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from langchain_core.tools import tool

MAX_RESULTS = 5
TIMEOUT_SECONDS = 10
MAX_PAGE_CHARS = 8000  # cap on page text handed to the model (tokens cost money and fill the context)


@tool
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Use it for current events or specific facts
    you are not sure about. Returns titles, URLs and short snippets."""
    try:
        results = DDGS(timeout=TIMEOUT_SECONDS).text(query, max_results=MAX_RESULTS)
    except RatelimitException:
        return "SEARCH_FAILED: DuckDuckGo rate-limited the request (too many searches). Try again in a minute."
    except TimeoutException:
        return f"SEARCH_FAILED: DuckDuckGo didn't respond within {TIMEOUT_SECONDS} seconds."
    except DDGSException as err:
        # ddgs reports "nothing found" as an exception too, so separate it from real failures.
        if "no results" in str(err).lower():
            return f"NO_RESULTS: nothing found for '{query}'."
        return f"SEARCH_FAILED: {err}"

    # DuckDuckGo sometimes returns ad/redirect links like "/go/v1/..." with no domain. Drop them:
    # the model can't open or cite them.
    results = [r for r in (results or []) if str(r.get("href", "")).startswith(("http://", "https://"))]
    if not results:
        return f"NO_RESULTS: nothing found for '{query}'."

    lines = [f"RESULTS for '{query}':"]
    for i, r in enumerate(results, start=1):
        lines.append(f"{i}. {r.get('title', '(no title)')}\n   URL: {r.get('href', '(no url)')}\n   {r.get('body', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------- news_search

NEWS_PERIODS = {"day": "d", "week": "w", "month": "m"}


@tool
def news_search(query: str, period: str = "week") -> str:
    """Search recent NEWS articles with DuckDuckGo News. Use this for news, headlines and
    "what's happening" questions instead of web_search. Returns dated articles with source and URL.
    period: "day", "week" (default) or "month" - how far back to look."""
    timelimit = NEWS_PERIODS.get(period, "w")
    try:
        results = DDGS(timeout=TIMEOUT_SECONDS).news(query, max_results=MAX_RESULTS, timelimit=timelimit)
    except RatelimitException:
        return "SEARCH_FAILED: DuckDuckGo rate-limited the request (too many searches). Try again in a minute."
    except TimeoutException:
        return f"SEARCH_FAILED: DuckDuckGo didn't respond within {TIMEOUT_SECONDS} seconds."
    except DDGSException as err:
        if "no results" in str(err).lower():
            return f"NO_RESULTS: no news found for '{query}' in the past {period}."
        return f"SEARCH_FAILED: {err}"

    results = [r for r in (results or []) if str(r.get("url", "")).startswith(("http://", "https://"))]
    if not results:
        return f"NO_RESULTS: no news found for '{query}' in the past {period}."

    lines = [f"NEWS for '{query}' (past {period}):"]
    for i, r in enumerate(results, start=1):
        date = str(r.get("date", ""))[:10] or "(no date)"
        lines.append(f"{i}. [{date}] {r.get('title', '(no title)')} - {r.get('source', '')}\n"
                     f"   URL: {r.get('url')}\n   {r.get('body', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------- get_weather

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Open-Meteo reports conditions as WMO weather codes; translate the common ones.
WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow",
    80: "light showers", 81: "showers", 82: "violent showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


@tool
def get_weather(city: str, country: str = "") -> str:
    """Get the CURRENT weather for a city: temperature (°C), conditions and wind.
    Use this for any weather question instead of web_search.
    city: the city name only, e.g. "Torrance". country: e.g. "United States" or "US" (optional, helps pick the right city)."""
    try:
        # Step 1: city name -> coordinates (geocoding).
        geo = httpx.get(GEOCODE_URL, params={"name": city, "count": 10, "format": "json"}, timeout=TIMEOUT_SECONDS)
        geo.raise_for_status()
        matches = geo.json().get("results") or []
        if country:
            c = country.strip().lower()
            matches = [m for m in matches if c in (m.get("country", "").lower(), m.get("country_code", "").lower())]
        if not matches:
            where = f"{city}, {country}" if country else city
            return f"CITY_NOT_FOUND: no city called '{where}'. Ask the user to check the city name and country."
        place = matches[0]  # Open-Meteo lists the most populous match first

        # Step 2: coordinates -> current weather.
        wx = httpx.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,weather_code,wind_speed_10m,wind_direction_10m",
                "timezone": "auto",
            },
            timeout=TIMEOUT_SECONDS,
        )
        wx.raise_for_status()
        now = wx.json()["current"]
    except httpx.TimeoutException:
        return f"WEATHER_FAILED: Open-Meteo didn't respond within {TIMEOUT_SECONDS} seconds."
    except httpx.HTTPStatusError as err:
        return f"WEATHER_FAILED: Open-Meteo returned HTTP {err.response.status_code}."
    except (httpx.HTTPError, KeyError, ValueError) as err:
        return f"WEATHER_FAILED: {type(err).__name__}: {err}"

    name = ", ".join(p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p)
    conditions = WEATHER_CODES.get(now.get("weather_code"), f"weather code {now.get('weather_code')}")
    return (
        f"WEATHER for {name} (local time {now.get('time')}):\n"
        f"  Temperature: {now.get('temperature_2m')} °C\n"
        f"  Conditions: {conditions}\n"
        f"  Wind: {now.get('wind_speed_10m')} km/h from {now.get('wind_direction_10m')}°\n"
        f"  Source: https://open-meteo.com"
    )


# ----------------------------------------------------------- convert_currency

RATES_URL = "https://open.er-api.com/v6/latest/"  # ExchangeRate-API open access: no key, updated daily


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert money between currencies using today's exchange rates (ExchangeRate-API, updated daily).
    Use 3-letter currency codes, e.g. USD, EUR, JPY, GBP, TWD. Use this instead of web_search for exchange rates."""
    src, dst = from_currency.strip().upper(), to_currency.strip().upper()
    if src == dst:
        return f"CONVERSION: {amount} {src} = {amount} {dst} (same currency)."
    try:
        resp = httpx.get(RATES_URL + src, timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
        data = resp.json()
    except httpx.TimeoutException:
        return f"CURRENCY_FAILED: the exchange-rate service didn't respond within {TIMEOUT_SECONDS} seconds."
    except httpx.HTTPStatusError as err:
        return f"CURRENCY_FAILED: the exchange-rate service returned HTTP {err.response.status_code}."
    except (httpx.HTTPError, ValueError) as err:
        return f"CURRENCY_FAILED: {type(err).__name__}: {err}"

    # This API answers 200 even for errors, so check its own "result" field.
    if data.get("result") != "success":
        if data.get("error-type") == "unsupported-code":
            return f"UNKNOWN_CURRENCY: '{src}' isn't a supported currency code."
        return f"CURRENCY_FAILED: the exchange-rate service said '{data.get('error-type', 'unknown error')}'."
    rate = data.get("rates", {}).get(dst)
    if rate is None:
        return f"UNKNOWN_CURRENCY: '{dst}' isn't a supported currency code."

    converted = round(amount * rate, 2)
    return (f"CONVERSION: {amount} {src} = {converted} {dst} (1 {src} = {rate} {dst}; "
            f"rates updated {data.get('time_last_update_utc')}; Rates By Exchange Rate API: https://www.exchangerate-api.com)")


# ----------------------------------------------------------------- fetch_page

class _TextExtractor(HTMLParser):
    """Collects the visible text of an HTML page, skipping scripts, styles and navigation."""

    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "svg"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def _blocked_host(host: str) -> bool:
    """Refuse local/private addresses so a page can't make the agent probe your own machine or network."""
    if host in {"localhost", ""} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False  # a normal domain name
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved


@tool
def fetch_page(url: str) -> str:
    """Open a web page and return its readable text (first part only), so you can read
    or summarize an article. Use it on URLs from web_search results or URLs the user gives."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return f"PAGE_FAILED: '{url}' is not an http(s) URL."
    if _blocked_host(parsed.hostname or ""):
        return f"PAGE_FAILED: refusing to open local or private address '{parsed.hostname}'."
    try:
        resp = httpx.get(
            url,
            timeout=TIMEOUT_SECONDS,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (research-agent learning project)"},
        )
        resp.raise_for_status()
    except httpx.TimeoutException:
        return f"PAGE_FAILED: the page didn't load within {TIMEOUT_SECONDS} seconds."
    except httpx.HTTPStatusError as err:
        return f"PAGE_FAILED: the site returned HTTP {err.response.status_code}."
    except httpx.HTTPError as err:
        return f"PAGE_FAILED: couldn't load the page ({type(err).__name__})."

    content_type = resp.headers.get("content-type", "")
    if "html" not in content_type and "text" not in content_type:
        return f"PAGE_FAILED: not a text page (content type: {content_type or 'unknown'})."

    if "html" in content_type:
        extractor = _TextExtractor()
        extractor.feed(resp.text)
        text = "\n".join(extractor.parts)
    else:
        text = resp.text
    if not text.strip():
        return "PAGE_FAILED: the page loaded but had no readable text (it may need JavaScript)."

    truncated = len(text) > MAX_PAGE_CHARS
    text = text[:MAX_PAGE_CHARS]
    note = f"\n[Truncated: showing the first {MAX_PAGE_CHARS} characters.]" if truncated else ""
    return f"PAGE from {resp.url}:\n{text}{note}"


ALL_TOOLS = [web_search, news_search, get_weather, convert_currency, fetch_page]
