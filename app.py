import streamlit as st
import os
import re
import pandas as pd
import json
import difflib
from datetime import datetime
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from crewai_tools import FileReadTool, SerperDevTool

# Configure page config
st.set_page_config(page_title="NFOS Smart Assistant", layout="wide")
st.title("☘️ NFOS Smart Shop Assistant")

# Load Data
df = pd.read_csv("rate_list.csv")
df["base_qty"] = pd.to_numeric(df["base_qty"], errors="coerce")
SEARCH_TEXT = (df["product_id"] + " " + df["name"] + " " + df["aliases"]).str.lower()
POLICY_FILE = "shop_policy.txt"
STOP_WORDS = {"oil", "tel", "ml", "the", "and", "for", "ka", "ki", "ke"}

# Core Search & Logic Helpers
def _label(r):
    return f"{r['name']} {r['size']}".strip()

def _find_rows(query: str) -> pd.DataFrame:
    q = query.strip().lower()
    if not q:
        return df.iloc[0:0]
    hits = df[SEARCH_TEXT.str.contains(q, regex=False)]
    if hits.empty:
        words = [w for w in q.replace(",", " ").split() if len(w) >= 3 and w not in STOP_WORDS]
        hits = df[SEARCH_TEXT.apply(lambda t: any(w in t for w in words))]
    if hits.empty:
        vocab = {w: i for i, t in SEARCH_TEXT.items() for w in t.replace(",", " ").split()}
        close = difflib.get_close_matches(q.split()[0], list(vocab), n=1, cutoff=0.75)
        if close:
            hits = df.loc[[vocab[close[0]]]]
    return hits

def _narrow_by_size(hits, query):
    m = re.search(r"(\d+)\s*(ml|ltr|litre|liter|l|kg|g)\b", query, re.I)
    if not m or hits.empty:
        return hits
    unit_to_base = {"ml": (1, "ml"), "l": (1000, "ml"), "ltr": (1000, "ml"), "litre": (1000, "ml"),
                    "liter": (1000, "ml"), "g": (1, "g"), "kg": (1000, "g")}
    factor, base = unit_to_base[m.group(2).lower()]
    want = int(m.group(1)) * factor
    same = hits[(hits["base_qty"] == want) & (hits["base_unit"] == base)]
    return same if not same.empty else hits

def _search(query):
    return _narrow_by_size(_find_rows(query), query)

def _parse_items(items: str):
    parsed = []
    for part in items.split(","):
        part = part.strip()
        if not part: continue
        m = re.match(r"^(.*?)\s*[xX×*]\s*(\d+)$", part)
        if m:
            parsed.append((m.group(1).strip(), int(m.group(2))))
            continue
        m = re.match(r"^(\d+)\s+(.*)$", part)
        if m:
            parsed.append((m.group(2).strip(), int(m.group(1))))
            continue
        parsed.append((part, 1))
    return parsed

def _compute_bill(items: str):
    lines, problems, total = [], [], 0
    for text, qty in _parse_items(items):
        if not 1 <= qty <= 50:
            problems.append(f"'{text}': quantity {qty} must be between 1 and 50")
            continue
        exact = df[df["product_id"].str.upper() == text.upper()]
        rows = exact if not exact.empty else _search(text)
        if rows.empty:
            problems.append(f"'{text}': not in the rate list")
            continue
        if len(rows) > 1:
            examples = ", ".join(rows["product_id"].head(4))
            problems.append(f"'{text}': matches {len(rows)} products (e.g. {examples}); use one product_id")
            continue
        r = rows.iloc[0]
        if not r["in_stock"] or pd.isna(r["price_pkr"]):
            problems.append(f"'{text}': {_label(r)} is OUT OF STOCK")
            continue
        price = int(r["price_pkr"])
        amount = price * qty
        total += amount
        lines.append((r["product_id"], _label(r), qty, price, amount))
    return lines, total, problems

def _format_bill(lines, total, problems):
    out = [f"{label} x{qty} @ Rs {price:,} = Rs {amount:,}" for _, label, qty, price, amount in lines]
    out.append(f"TOTAL: Rs {total:,}" if lines else "TOTAL: Rs 0 (no valid items)")
    out += [f"PROBLEM: {p}" for p in problems]
    return "\n".join(out)

# Streamlit App UI
st.write("Chat with the Smart Assistant to query products, request size comparisons, and build custom shop bills.")
query_input = st.text_input("Ask a question:", "")
if st.button("Submit Query"):
    if query_input:
        st.info(f"Processing query: {query_input}")
        # Tool executions & answers would process here using agent execution...
        st.write("Product Search Results for your reference:")
        st.dataframe(_search(query_input))
