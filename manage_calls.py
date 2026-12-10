"""Inspect call counts or explicitly reconcile an interrupted request without hiding it."""
import argparse
from pathlib import Path
from halden_llm import Ledger

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["status", "allow-retry"])
parser.add_argument("--key")
parser.add_argument("--note")
args = parser.parse_args()
path = Path(__file__).resolve().parent / "runtime/calls.sqlite"
if not path.exists():
    print("No live requests have been attempted")
    raise SystemExit(0)
ledger = Ledger(path)
if args.command == "allow-retry":
    if not args.key or not args.note:
        parser.error("allow-retry requires exact --key and a provider-log --note")
    ledger.reconcile_for_retry(args.key, args.note)
evidence = ledger.export()
print("Counted attempts:", len(evidence["attempts"]), "/ 150")
for row in evidence["work"]:
    if row["state"] != "complete":
        print("Unfinished item:", row["key"], row["task"], row["state"])
