"""Run the research agent and watch each step.

Chat mode (back and forth):   python main.py
One question, then quit:      python main.py "What is the latest version of LangGraph?"
"""

import sys

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent import build_graph


def run_turn(app, question: str, config: dict) -> None:
    """Send one question through the graph, print each step, then the answer."""
    # The counters reset to 0 every turn; messages are ADDED to the saved conversation.
    start = {"messages": [HumanMessage(question)], "tool_count": 0, "search_count": 0}
    final = None
    # stream_mode="updates" yields one item per node run, so you see the loop happen.
    for step in app.stream(start, config={**config, "recursion_limit": 20}, stream_mode="updates"):
        for node, update in step.items():
            msg = update["messages"][-1]
            if node == "agent" and getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                    print(f"[agent] calls {call['name']}({args})")
            elif node == "tools":
                for m in update["messages"]:
                    print(f"[tools] {m.content.splitlines()[0]}")
            else:
                print("[agent] answers (no more tool calls)")
                final = msg.content
    print("\n" + "-" * 60 + f"\n{final}\n" + "-" * 60)


def chat() -> None:
    # The checkpointer saves the state after every turn, keyed by thread_id.
    # Same thread_id = same conversation. It lives in memory, so it's gone when you quit.
    app = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "chat-1"}}

    print("Research agent. Ask anything. Type 'quit' to stop.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break
        run_turn(app, question, config)
        print()


def main() -> None:
    if len(sys.argv) > 1:
        # One-shot mode: no memory needed.
        app = build_graph()
        question = " ".join(sys.argv[1:])
        print(f"Question: {question}\n")
        run_turn(app, question, config={})
    else:
        chat()


if __name__ == "__main__":
    main()
