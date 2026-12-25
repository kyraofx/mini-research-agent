"""Offline tests: DuckDuckGo is faked, so these never touch the network or cost anything."""

import sys
from pathlib import Path
from unittest.mock import patch

from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tools  # noqa: E402
from agent import route  # noqa: E402


def fake_search(results=None, error=None):
    """Replace DDGS with a fake that returns `results` or raises `error`."""
    patcher = patch.object(tools, "DDGS")
    mock_cls = patcher.start()
    if error:
        mock_cls.return_value.text.side_effect = error
    else:
        mock_cls.return_value.text.return_value = results
    return patcher


def run(query="test"):
    return tools.web_search.invoke({"query": query})


def test_results_include_urls():
    p = fake_search([{"title": "LangGraph 1.3", "href": "https://example.com/lg", "body": "Release notes"}])
    try:
        out = run()
    finally:
        p.stop()
    assert out.startswith("RESULTS")
    assert "https://example.com/lg" in out


def test_empty_list_is_not_found():
    p = fake_search([])
    try:
        assert run().startswith("NO_RESULTS")
    finally:
        p.stop()


def test_no_results_exception_is_not_found():
    p = fake_search(error=DDGSException("No results found."))
    try:
        assert run().startswith("NO_RESULTS")
    finally:
        p.stop()


def test_rate_limit_is_failure():
    p = fake_search(error=RatelimitException("202 Ratelimit"))
    try:
        out = run()
    finally:
        p.stop()
    assert out.startswith("SEARCH_FAILED")
    assert "rate-limited" in out


def test_timeout_is_failure():
    p = fake_search(error=TimeoutException("timed out"))
    try:
        assert run().startswith("SEARCH_FAILED")
    finally:
        p.stop()


def test_route_goes_to_tools_when_model_asks():
    msg = AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "x"}, "id": "1"}])
    assert route({"messages": [msg], "tool_count": 0, "search_count": 0}) == "tools"


def test_route_ends_when_model_answers():
    assert route({"messages": [AIMessage(content="The sky is blue.")], "tool_count": 0, "search_count": 0}) == "__end__"


# ---------------------------------------------------------------- get_weather / fetch_page

import httpx  # noqa: E402


def fake_response(json_data=None, status=200, text="", content_type="application/json", url="https://example.com"):
    req = httpx.Request("GET", url)
    if json_data is not None:
        return httpx.Response(status, json=json_data, request=req)
    return httpx.Response(status, text=text, headers={"content-type": content_type}, request=req)


TORRANCE = {"results": [{"name": "Torrance", "admin1": "California", "country": "United States",
                         "country_code": "US", "latitude": 33.8, "longitude": -118.3}]}
CURRENT = {"current": {"time": "2026-12-24T18:00", "temperature_2m": 12.4, "weather_code": 1,
                       "wind_speed_10m": 10.0, "wind_direction_10m": 278}}


def test_weather_success():
    with patch.object(tools.httpx, "get", side_effect=[fake_response(TORRANCE), fake_response(CURRENT)]):
        out = tools.get_weather.invoke({"city": "Torrance", "country": "US"})
    assert out.startswith("WEATHER for Torrance, California, United States")
    assert "12.4 °C" in out and "mainly clear" in out and "10.0 km/h" in out


def test_weather_city_not_found():
    with patch.object(tools.httpx, "get", return_value=fake_response({})):
        assert tools.get_weather.invoke({"city": "Glorbnaxville"}).startswith("CITY_NOT_FOUND")


def test_weather_wrong_country_is_not_found():
    with patch.object(tools.httpx, "get", return_value=fake_response(TORRANCE)):
        assert tools.get_weather.invoke({"city": "Torrance", "country": "France"}).startswith("CITY_NOT_FOUND")


def test_weather_timeout_is_failure():
    with patch.object(tools.httpx, "get", side_effect=httpx.ReadTimeout("slow")):
        assert tools.get_weather.invoke({"city": "Torrance"}).startswith("WEATHER_FAILED")


def test_fetch_page_extracts_text_and_skips_scripts():
    html = "<html><head><script>var x=1</script></head><body><nav>Menu</nav><h1>Title</h1><p>Body text.</p></body></html>"
    with patch.object(tools.httpx, "get", return_value=fake_response(text=html, content_type="text/html")):
        out = tools.fetch_page.invoke({"url": "https://example.com/a"})
    assert out.startswith("PAGE from")
    assert "Title" in out and "Body text." in out
    assert "var x" not in out and "Menu" not in out


def test_fetch_page_truncates_long_pages():
    long_text = "word " * 5000  # 25,000 characters
    with patch.object(tools.httpx, "get", return_value=fake_response(text=long_text, content_type="text/plain")):
        out = tools.fetch_page.invoke({"url": "https://example.com/long"})
    assert "[Truncated" in out
    assert len(out) < tools.MAX_PAGE_CHARS + 200


def test_fetch_page_404_is_failure():
    with patch.object(tools.httpx, "get", return_value=fake_response(text="nope", status=404, content_type="text/html")):
        out = tools.fetch_page.invoke({"url": "https://example.com/missing"})
    assert out.startswith("PAGE_FAILED") and "404" in out


def test_fetch_page_blocks_local_addresses():
    for url in ["http://localhost:8000", "http://127.0.0.1/admin", "http://192.168.1.1", "file:///etc/passwd"]:
        assert tools.fetch_page.invoke({"url": url}).startswith("PAGE_FAILED"), url


def test_search_cap_enforced_in_code():
    """The 6th web_search request is answered with SEARCH_LIMIT and never reaches DuckDuckGo."""
    import agent
    with patch.object(agent, "make_llm"):
        app = agent.build_graph()
    tools_node = app.builder.nodes["tools"].runnable
    msg = AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "x"}, "id": "6"}])
    p = fake_search([{"title": "t", "href": "https://e.com", "body": "b"}])
    try:
        out = tools_node.invoke({"messages": [msg], "tool_count": 5, "search_count": 5})
        assert tools.DDGS.return_value.text.call_count == 0
    finally:
        p.stop()
    assert out["messages"][0].content.startswith("SEARCH_LIMIT")
    assert out["search_count"] == 5


def test_relative_redirect_links_are_dropped():
    p = fake_search([{"title": "Ad", "href": "/go/v1/abc", "body": "x"},
                     {"title": "Real", "href": "https://example.com/real", "body": "y"}])
    try:
        out = run()
    finally:
        p.stop()
    assert "/go/v1" not in out and "https://example.com/real" in out


def test_news_results_have_date_source_url():
    p = patch.object(tools, "DDGS"); m = p.start()
    m.return_value.news.return_value = [{"date": "2026-12-25T01:31:50+00:00", "title": "King tides",
                                         "source": "KING 5", "url": "https://example.com/n", "body": "Flooding"}]
    try:
        out = tools.news_search.invoke({"query": "Seattle"})
    finally:
        p.stop()
    assert out.startswith("NEWS") and "[2026-12-25]" in out and "KING 5" in out and "https://example.com/n" in out


def test_news_rate_limit_is_failure():
    p = patch.object(tools, "DDGS"); m = p.start()
    m.return_value.news.side_effect = RatelimitException("202")
    try:
        assert tools.news_search.invoke({"query": "x"}).startswith("SEARCH_FAILED")
    finally:
        p.stop()


# ---------------------------------------------------------------- currency

def test_currency_success():
    data = {"result": "success", "time_last_update_utc": "Fri, 25 Dec 2026", "rates": {"TWD": 32.0}}
    with patch.object(tools.httpx, "get", return_value=fake_response(data)):
        out = tools.convert_currency.invoke({"amount": 250, "from_currency": "usd", "to_currency": "twd"})
    assert out.startswith("CONVERSION") and "8000.0 TWD" in out and "exchangerate-api.com" in out


def test_currency_unknown_target_code():
    data = {"result": "success", "rates": {"EUR": 0.9}}
    with patch.object(tools.httpx, "get", return_value=fake_response(data)):
        out = tools.convert_currency.invoke({"amount": 5, "from_currency": "USD", "to_currency": "XYZ"})
    assert out.startswith("UNKNOWN_CURRENCY") and "'XYZ'" in out


def test_currency_unknown_source_code():
    data = {"result": "error", "error-type": "unsupported-code"}
    with patch.object(tools.httpx, "get", return_value=fake_response(data)):
        out = tools.convert_currency.invoke({"amount": 5, "from_currency": "XYZ", "to_currency": "USD"})
    assert out.startswith("UNKNOWN_CURRENCY") and "'XYZ'" in out


def test_currency_same_code_skips_api():
    with patch.object(tools.httpx, "get") as g:
        out = tools.convert_currency.invoke({"amount": 5, "from_currency": "USD", "to_currency": "usd"})
    assert out.startswith("CONVERSION") and g.call_count == 0
