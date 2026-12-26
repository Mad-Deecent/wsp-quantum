#!/usr/bin/env python3
"""Read-only SQLite audit of Hermes session_model_usage for transparent AI provenance disclosure."""
import argparse
import datetime
import os
import sqlite3


def fmt_ts(ts):
    if not ts:
        return "-"
    tz = datetime.timezone(datetime.timedelta(hours=-8))
    return datetime.datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M PST")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.expanduser("~/.hermes/state.db"))
    ap.add_argument("--session", required=True, help="Hermes session ID")
    ap.add_argument("--since", default="2026-12-01", help="Filter entries last_seen >= YYYY-MM-DD")
    args = ap.parse_args()

    since_ts = datetime.datetime.strptime(args.since, "%Y-%m-%d").replace(
        tzinfo=datetime.timezone(datetime.timedelta(hours=-8))
    ).timestamp()

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT model, billing_provider, task, api_call_count, output_tokens, first_seen, last_seen
        FROM session_model_usage
        WHERE session_id = ? AND last_seen >= ? AND (task IS NULL OR task = '')
        ORDER BY first_seen
        """,
        (args.session, since_ts),
    ).fetchall()
    print(f"=== Primary Orchestrator Model Usage (session={args.session}, since={args.since}) ===")
    for model, prov, _task, calls, out_tok, fseen, lseen in rows:
        print(f"  {model:28s} | {str(prov):16s} | calls={calls:5d} | out={out_tok:8d} | {fmt_ts(fseen)} -> {fmt_ts(lseen)}")


if __name__ == "__main__":
    main()
