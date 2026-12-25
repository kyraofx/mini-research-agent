# Research Agent

A tool-using research agent built with LangGraph that decides when to search the web, read the news, check the weather, convert currencies, or open a page, and cites its sources.

*Part of [Workshop](https://github.com/kyraofx/workshop) — a collection of hands-on technical learning projects.*

**Category:** AI Agents & Orchestration  
**Learning Focus:** Agent loops, tool routing, and LangGraph state  
**Created:** December 2026  
**Status:** Completed  
**Availability:** Local Only

## Overview

Research Agent was created to explore how an AI agent works under the hood by building the agent loop by hand as a LangGraph graph instead of using a ready-made agent.

Users can ask single questions or chat back and forth. The agent picks the right tool for each question, or none, and says when it can't find an answer instead of guessing.

## Features

- 5 tools: web search, news search, weather, currency conversion, and page reading
- Tool selection by the AI model
- Source citations in every answer that uses a tool
- Separate "not found" and "tool failed" responses
- Search retries with reworded queries
- Search and tool-call limits enforced in code
- Chat mode with conversation memory
- Step-by-step tool-call output
- Blocking of local and private addresses in page reading
- Prompt-injection guard for page content
- Offline automated tests

## Technologies

- Python
- LangGraph
- LangChain
- OpenRouter API
- Claude Haiku 5.5
- DuckDuckGo search (`ddgs`)
- Open-Meteo API
- ExchangeRate-API
- HTTPX
- pytest

## How It Works

1. The user's question is added to the graph state.
2. The agent node sends the conversation to the AI model through OpenRouter.
3. The model either answers or requests one or more tools.
4. A conditional edge routes tool requests to the tools node, or ends the run.
5. The tools node runs the tools and returns their results to the agent.
6. The loop repeats until the model answers or reaches the limit of 5 searches and 8 tool calls per question.
7. In chat mode, a checkpointer saves the conversation between turns.

## Tools

| Tool | Description |
|---|---|
| `web_search` | Search the web and return titles, URLs, and snippets |
| `news_search` | Search recent news and return dated articles |
| `get_weather` | Retrieve current temperature, conditions, and wind for a city |
| `convert_currency` | Convert an amount using today's exchange rate |
| `fetch_page` | Read the text of a web page |

## Project Structure

- `agent.py` — LangGraph graph, routing, limits, and system prompt
- `tools.py` — Tool definitions and error handling
- `main.py` — Command-line chat and single-question modes
- `tests/` — Automated software tests
- `requirements.txt` — Project dependencies
- `.env.example` — Environment configuration template
- `.gitignore` — Excluded local and sensitive files
- `README.md` — Project documentation

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your OpenRouter API key:

```bash
cp .env.example .env
```

```env
OPENROUTER_API_KEY=your_api_key
```

The app reads `.env` in this folder first, then a shared `.env` one folder up (`workshop/.env`). Never commit `.env`; `.gitignore` keeps it out of Git.

Start a chat, or ask a single question:

```bash
python main.py
python main.py "What is the latest version of LangGraph?"
```

Run automated tests:

```bash
python -m pytest -q
```

## Testing & Results

| Test Scenario | Result |
|---|---|
| Current fact (latest LangGraph version) | Searched and answered with sources |
| General knowledge question | Answered without tools |
| Made-up topic | 5 reworded searches, then "I couldn't find that" |
| Weather in a real city | Weather tool only |
| Weather in a fake city | "City not found" |
| Weather and news in one question | Two tools called in parallel |
| Latest local news | One news search with dated headlines |
| USD to TWD | Converted with rate date and source |
| Unknown currency code | Rejected, no invented rate |
| Broken URL | "The page won't load" |
| Chat follow-up question | Context kept from the previous turn |
| Sixth search request | Refused by code |
| Local or private URL | Refused |

All 23 automated tests passed locally. Live scenarios were tested against the real APIs.

## Limitations

- Weather is current conditions only, with no forecast.
- DuckDuckGo access is unofficial and can be rate-limited.
- Page reading can't load JavaScript-rendered content and reads only the first 8,000 characters.
- Chat memory is lost when the program exits.

Exchange rates: [Rates By Exchange Rate API](https://www.exchangerate-api.com). Weather data: [Open-Meteo](https://open-meteo.com).

---

### About Workshop

Workshop is my personal collection of small technical projects created to explore technologies through hands-on learning and experimentation.

Projects are intentionally limited in scope. They may be deployed, run locally, remain experimental, or be unfinished. They are not intended for production use or active maintenance.
