"""demo_role_adaptive.py — Interactive Role-Adaptive Text2SQL Demo."""

import os
import sys

from dotenv import load_dotenv
from safecoarsen.paths import ENV_FILE
load_dotenv(ENV_FILE)

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo.duckdb")

BANNER = """
════════════════════════════════════════════════════════════════════════
  SafeCoarsen — Role-Adaptive Text2SQL Demo
  Natural language → SQL → SafeCoarsen → safe output
════════════════════════════════════════════════════════════════════════

  The agent generates SQL from your question.
  SafeCoarsen automatically coarsens the output for your role.
  The agent never sees the rewrite.

  Commands:
    !set role <vp|associate|intern>        switch role
    !set predicate <contributor|diversity> switch safety predicate
    !role                                  show current role
    !predicate                             show current predicate
    quit                                   exit

  Example questions:
    "What is the average salary by department?"
        "How many employees are in each department?"
    "Which department has the highest average salary?"
"""

ROLES      = ["vp", "associate", "intern"]
PREDICATES = ["contributor", "diversity"]
ROLE_K     = {"vp": 1, "associate": 5, "intern": 10}


def prompt_role() -> str:
    sys.stdout.write("\n  Available roles:\n")
    for r in ROLES:
        sys.stdout.write(f"    {r:<12s}  (k_threshold = {ROLE_K[r]})\n")
    sys.stdout.flush()
    while True:
        sys.stdout.write("\n  Enter your role [vp/associate/intern]: ")
        sys.stdout.flush()
        role = sys.stdin.readline().strip().lower()
        if role in ROLES:
            return role
        sys.stdout.write(f"  Unknown role '{role}'. Choose from: {', '.join(ROLES)}\n")
        sys.stdout.flush()


def separator(char: str = "─", width: int = 72) -> str:
    return char * width


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    if not os.path.exists(DB_PATH):
        print(f"Error: {DB_PATH} not found. Run 'python -m safecoarsen.datasets.setup_demo_db' first.")
        sys.exit(1)

    print(BANNER)

    from text2sql_agent import Text2SQLSession

    role = prompt_role()

    print(f"\n  Starting session as {role.upper()} (k_threshold = {ROLE_K[role]})...")
    session = Text2SQLSession(db_path=DB_PATH)
    session.set_role(role)

    print(f"  Ready. Type your question or a command.\n")
    print(separator("═"))

    try:
        while True:
            try:
                sys.stdout.write("\nUser: ")
                sys.stdout.flush()
                user_input = sys.stdin.readline().strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nAI: Session ended.")
                break

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                print("AI: Goodbye.")
                break

            # !role — show current role
            if user_input.lower() == "!role":
                print(f"AI: Current role: {session.role.upper()}  (k_threshold = {session.k})")
                continue

            # !predicate — show current predicate
            if user_input.lower() == "!predicate":
                print(f"AI: Current predicate: {session.predicate}")
                continue

            # !set role <name>
            if user_input.lower().startswith("!set role"):
                parts = user_input.split()
                if len(parts) < 3:
                    print("AI: Usage: !set role <vp|associate|intern>")
                    continue
                new_role = parts[2].lower()
                if session.set_role(new_role):
                    print(f"AI: Role updated → {session.role.upper()}  (k_threshold = {session.k})")
                else:
                    print(f"AI: Unknown role '{new_role}'. Choose from: {', '.join(ROLES)}")
                continue

            # !set predicate <name>
            if user_input.lower().startswith("!set predicate"):
                parts = user_input.split()
                if len(parts) < 3:
                    print("AI: Usage: !set predicate <contributor|diversity>")
                    continue
                new_pred = parts[2].lower()
                if session.set_predicate(new_pred):
                    print(f"AI: Predicate updated → {session.predicate}")
                    if session.predicate == "contributor":
                        print(f"    Safety: at least k={session.k} contributors per group")
                    else:
                        print(f"    Safety: at least d distinct seniority levels per group")
                else:
                    print(f"AI: Unknown predicate '{new_pred}'. Choose from: {', '.join(PREDICATES)}")
                continue

            # Unknown ! command
            if user_input.startswith("!"):
                print(f"AI: Unknown command '{user_input}'. Type 'quit' to exit.")
                continue

            # Natural language question
            print(separator())
            session.ask(user_input)
            print(separator())

    finally:
        session.close()


if __name__ == "__main__":
    main()