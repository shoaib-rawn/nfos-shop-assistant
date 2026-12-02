# NFOS Smart Shop Assistant

A tool-using AI agent (CrewAI + Groq) for Nature's Fresh Organic Store, Islamabad.
It answers prices and stock, makes exact bills and receipts, compares bottle sizes,
reads the shop policy, and compares prices with online shops. It decides by itself
which of its 6 tools to use. Every total is calculated in Python, and a code guardrail
rejects any amount that no tool produced.

Data: rate_list.csv was parsed from the shop's PDF rate list (December 2026).
Stack: CrewAI, Groq (openai/gpt-oss-120b), Serper, pandas, Streamlit.
