"""Chatbot for the Unbreakable Eye analytics platform.

A thin, security-first layer on top of a free-tier LLM that answers
natural-language questions about the shop's CCTV analytics.

The chatbot uses a tool-calling pattern:
  1. The LLM receives a system prompt describing the database schema.
  2. The LLM either calls a pre-built metric tool OR generates a
     parameterised query intent (a small JSON describing a SELECT).
  3. sql_safety.py validates the query intent before any SQL is built.
  4. The query runs against a read-only Postgres role, scoped to the
     calling user's cameras.
  5. Results are summarised back to the user by the LLM.

Never trust the LLM's output as SQL. The LLM only ever returns a
"query intent" (a dict with whitelisted table + whitelisted fields +
parameterised filters). The actual SQL is built by sql_safety.py.
"""
