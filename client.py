"""CLI chat client for the Budget AI Agent."""

import sys

import requests

SERVER_URL = "http://localhost:8000"


def chat(message: str) -> str:
    """Send a message to the budget agent and return the reply."""
    resp = requests.post(f"{SERVER_URL}/chat", json={"message": message}, timeout=60)
    resp.raise_for_status()
    return resp.json()["reply"]


def main() -> None:
    print("=" * 50)
    print("  Budget AI Agent - Chat Client")
    print("=" * 50)
    print("Type your message (or 'quit' to exit).\n")
    print("Examples:")
    print('  "I spent $50 on groceries"')
    print('  "Set my dining budget to $200"')
    print('  "How much have I spent this month?"')
    print('  "Am I over budget on groceries?"')
    print('  "Show me all categories"')
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        try:
            reply = chat(user_input)
            print(f"\nAgent: {reply}\n")
        except requests.ConnectionError:
            print("\n[Error] Cannot connect to server. Is budget_agent.py running?\n")
        except requests.HTTPError as e:
            print(f"\n[Error] Server returned an error: {e}\n")


if __name__ == "__main__":
    main()
