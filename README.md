# Research Agent

A tool-using research agent, built with LangGraph, that decides for itself when to search the web, read the news, check the weather, convert currencies, or open a page, and cites its sources.

*Part of [Workshop](https://github.com/kyraofx/workshop) — a collection of hands-on technical learning projects.*

**Category:** AI Agents & Orchestration  
**Learning Focus:** Agent Loops, Tool Routing, LangGraph State and Memory  
**Created:** December 2026  
**Status:** Completed  
**Availability:** Local Only

## Overview

Research Agent was created to explore how an AI agent works under the hood: a model that can call tools, decide which one fits the question, loop until it has enough information, and stop safely.

The agent loop is drawn by hand as a LangGraph graph instead of using a ready-made agent, so every step is visible and controllable. Hard limits are enforced in code, not only requested in the prompt. Users can ask single questions or chat back and forth, and the agent remembers the conversation.

## Features

- Five tools, each for a different job: web search, news search, current weather, currency conversion, and page reading
- Tool routing: the model picks the right tool, or none, for each question
- Answers general-knowledge questions directly without tools
- Source URLs cited for every claim that comes from a tool
- "I couldn't find that" instead of guessing when searches come up empty
- Separate messages for "nothing found" and "the tool failed"
- Search retries with different wording, capped at 5 searches per question
- A cap of 8 tool calls per question, enforced in code
- Chat mode with conversation memory (LangGraph checkpointer)
- Step-by-step output that shows every tool call as it happens
- Page reading limited to the first 8,000 characters, with local and private addresses blocked
- Page text treated as data, not instructions (a basic prompt-injection guard)
- 23 offline tests

## Technologies

- Python
- LangGraph
- LangChain (`langchain-core`, `langchain-openai`)
- OpenRouter API (Claude Haiku 5.5)
- DuckDuckGo search (`ddgs`)
- Open-Meteo API
- ExchangeRate-API
- HTTPX
- python-dotenv
- pytest

## How It Works

```
START → agent ──(did the model ask for a tool?)──▶ yes → tools ──┐
          ▲                                                       │
          └────────────────────── results ◀──────────────────────┘
        no → END (answer + sources)
```

1. The user's question is added to the graph's **state**, which holds the conversation and two counters: tool calls and searches.
2. The **agent** node sends the conversation and the system prompt to Claude Haiku through OpenRouter. The model either answers or asks for one or more tools.
3. A **conditional edge** checks the model's reply. If it asked for a tool, the graph goes to the **tools** node. Otherwise it ends.
4. The tools node runs each requested tool and adds the results to the state. A sixth search is refused in code with `SEARCH_LIMIT`.
5. The graph loops back to the agent, which reads the results and decides again.
6. After 8 tool calls, the agent is called without tools, so it has to answer with what it has.
7. In chat mode, a checkpointer saves the state after each turn under a thread ID, so follow-up questions keep their context.

Every tool returns text that starts with a status marker, such as `RESULTS`, `NO_RESULTS` or `SEARCH_FAILED`. The system prompt tells the model how to respond to each one. Tools never raise errors, so a failed lookup never crashes a run.

## Tools

| Tool | Input | Description |
|---|---|---|
| `web_search` | `query` | DuckDuckGo web search: up to 5 results with title, URL and snippet |
| `news_search` | `query`, `period` (day / week / month) | DuckDuckGo news: dated articles with source and URL |
| `get_weather` | `city`, `country` | Current temperature (°C), conditions and wind from Open-Meteo |
| `convert_currency` | `amount`, `from_currency`, `to_currency` | Today's exchange rate from ExchangeRate-API (166 currencies) |
| `fetch_page` | `url` | The readable text of a web page, first 8,000 characters |

## Example Run

```
You: What's the weather in Seattle and the latest news there?
[agent] calls get_weather(city='Seattle', country='United States')
[agent] calls web_search(query='Seattle news today')
[tools] WEATHER for Seattle, Washington, United States (local time 2026-12-24T18:15):
[tools] RESULTS for 'Seattle news today':
...
```

## Project Structure

- `agent.py` — LangGraph graph: state, agent and tools nodes, routing, limits and system prompt
- `tools.py` — The five tools and their error handling
- `main.py` — Command-line chat and single-question modes, with step-by-step output
- `tests/test_tools.py` — Offline tests with faked network calls
- `requirements.txt` — Project dependencies
- `.env.example` — Required environment variable
- `.gitignore` — Excluded local and sensitive files
- `README.md` — Project documentation

## How to Run

Clone the repository:

```bash
git clone https://github.com/kyraofx/mini-research-agent.git
cd mini-research-agent
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the folder above the project with an [OpenRouter](https://openrouter.ai) API key:

```bash
OPENROUTER_API_KEY=your-key-here
```

Start a chat:

```bash
python main.py
```

Or ask one question:

```bash
python main.py "What is the latest version of LangGraph?"
```

Run the tests:

```bash
python -m pytest -q
```

## Testing & Results

| Test Scenario | Result |
|---|---|
| Current fact (latest LangGraph version) | Searched, answered 1.3.6 with sources, and said it couldn't confirm the release date instead of inventing one |
| General knowledge (sky color, 17 × 23) | Answered directly with no tool calls |
| Nonexistent topic ("Glorbnax Treaty") | Searched 5 times with different wording, then said it couldn't find it |
| Weather in Torrance, USA | `get_weather` only: temperature, conditions and wind |
| Fake city | "City not found", asks for the city and country |
| Weather and news in one question | Called `get_weather` and a search in parallel |
| Latest news in Seattle | `news_search` with one call: dated headlines with sources |
| 250 USD in TWD | `convert_currency`, with the rate date and credit line |
| Unknown currency code | Named the unsupported code; no invented rate |
| Broken URL (404) | "The page won't load" with the reason |
| Follow-up question in chat | Resolved "its" from the previous turn |
| A sixth search request | Refused in code with `SEARCH_LIMIT` (offline test) |
| `localhost`, private IPs, `file://` URLs | Refused by `fetch_page` (offline test) |

The 23 offline tests fake DuckDuckGo and the HTTP APIs, so they run without network access or API cost. Live scenarios were run against the real APIs on 2026-12-24.

### Known Limitations

- Weather is current conditions only, with no forecast. Asked "Should I bring an umbrella tomorrow?", the agent falls back on searching third-party weather sites.
- DuckDuckGo access is unofficial and sometimes throttled. When throttled, it can return "no results" instead of a rate-limit error, which the agent can't tell apart.
- `fetch_page` can't read pages that load their content with JavaScript, and only reads the first 8,000 characters.
- Chat memory is in memory only and is lost when the program exits.

Exchange rates: [Rates By Exchange Rate API](https://www.exchangerate-api.com). Weather data: [Open-Meteo](https://open-meteo.com). This project is not affiliated with either.

---

### About Workshop

Workshop is my personal collection of small technical projects created to explore technologies through hands-on learning and experimentation.

Projects are intentionally limited in scope. They may be deployed, run locally, remain experimental, or be unfinished. They are not intended for production use or active maintenance.
