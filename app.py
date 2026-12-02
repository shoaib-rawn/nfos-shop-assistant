# NFOS Smart Shop Assistant - Streamlit app (one CrewAI agent with 6 tools)

# 1) sqlite fix for CrewAI on Streamlit Cloud (same trick as in PyBuddy)
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os, re, json, time, difflib
from datetime import datetime
from zoneinfo import ZoneInfo
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(page_title="NFOS Smart Shop Assistant", page_icon="🛒", layout="wide")

# 2) Keys from Streamlit secrets, set before the CrewAI tools are created
try:
    for _key in ("GROQ_API_KEY", "SERPER_API_KEY"):
        if _key in st.secrets:
            os.environ[_key] = st.secrets[_key]
except Exception:
    pass                                    # no secrets file (local run): use environment variables
os.environ.pop("OPENAI_API_KEY", None)
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from crewai_tools import FileReadTool, SerperDevTool

MODEL = "groq/openai/gpt-oss-120b"
RATE_LIST_FILE, POLICY_FILE, ISSUES_FILE = "rate_list.csv", "shop_policy.txt", "data_issues.txt"
RECEIPT_DIR = "receipts"
MAX_QTY, SEARCH_LIMIT = 50, 2
MAX_PACK = 20000                            # biggest amount built from bottles: 20 L or 20 kg
MAX_QUESTIONS, MAX_CHARS = 10, 300
STOP_WORDS = {"oil", "tel", "ml", "the", "and", "for", "ka", "ki", "ke", "litre", "liter", "litter",
              "ltr", "kg", "gram", "grams", "bottle", "bottles"}
EXAMPLES = [
    "Nariyal tel 250ml ka rate kya hai? Aur kya herbal shampoo available hai?",
    "Mujhe 2 coconut oil 250ml aur 1 castor oil 250ml chahiye. Mera naam Ali hai. Total batao aur receipt bana do.",
    "I want 2 litre coconut oil. Please make a receipt, my name is Ch Sahib.",
    "Sesame oil ka kaunsa size sab se sasta parta hai? Bari bottle lun ya chhoti?",
    "Is your Coconut Oil 250ml cheaper than other shops online?",
    "Mujhe 3 sesame oil 250ml aur 1 herbal shampoo chahiye, delivery shehar se bahar hogi. Total kitna banega?",
]

# 3) Data: the rate list parsed once from the shop's PDF in the Colab notebook
@st.cache_data
def load_rate_list():
    data = pd.read_csv(RATE_LIST_FILE)
    data["aliases"] = data["aliases"].fillna("")
    data["size"] = data["size"].fillna("")
    data["in_stock"] = data["in_stock"].astype(bool)
    data["price_pkr"] = data["price_pkr"].astype("Int64")
    data["base_qty"] = pd.to_numeric(data["base_qty"], errors="coerce")
    return data

df = load_rate_list()
SEARCH_TEXT = (df["product_id"] + " " + df["name"] + " " + df["aliases"]).str.lower()
# a size in the customer's words: 250ml, 2 litre, 2litter, 1.5 ltr, 1kg, 500gm
QUERY_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|ltrs?|lit+(?:er|re)s?|lt|l|kgs?|kilos?|grams?|gms?|g)\b", re.I)

# 4) Plain Python tool logic
def _label(r):
    return f"{r['name']} {r['size']}".strip()

def _unit_base(unit):
    u = unit.lower()
    if u == "ml":
        return 1, "ml"
    if u.startswith("l"):
        return 1000, "ml"                   # l, lt, ltr, litre, liter, litter
    if u.startswith("k"):
        return 1000, "g"                    # kg, kgs, kilo
    return 1, "g"                           # g, gm, gram

def _size_in_query(text):
    """'coconut oil 2 litre' -> (2000, 'ml'); no size -> None"""
    m = QUERY_SIZE.search(text)
    if not m:
        return None
    factor, base = _unit_base(m.group(2))
    return int(round(float(m.group(1)) * factor)), base

def _has_size(hits, size):
    want, base = size
    return bool(((hits["base_qty"] == want) & (hits["base_unit"] == base)).any())

def _find_rows(query):
    """Find products by id, name or alias: full phrase, then single words, then spelling fix."""
    q = query.strip().lower()
    if not q:
        return df.iloc[0:0]
    hits = df[SEARCH_TEXT.str.contains(q, regex=False)]
    words = [w for w in re.split(r"[\s,]+", q)
             if len(w) >= 3 and w not in STOP_WORDS and not QUERY_SIZE.fullmatch(w)]
    if hits.empty and words:
        hits = df[SEARCH_TEXT.apply(lambda t: any(w in t for w in words))]
    if hits.empty and words:
        vocab = {w: i for i, t in SEARCH_TEXT.items() for w in t.replace(",", " ").split()}
        close = difflib.get_close_matches(words[0], list(vocab), n=1, cutoff=0.75)
        if close:
            hits = df.loc[[vocab[close[0]]]]
    return hits

def _narrow_by_size(hits, query):
    size = _size_in_query(query)
    if not size or hits.empty:
        return hits
    want, base = size
    same = hits[(hits["base_qty"] == want) & (hits["base_unit"] == base)]
    return same if not same.empty else hits

def _search(query):
    return _narrow_by_size(_find_rows(query), query)

def _parse_items(items):
    """'COCONUT-OIL-250-ML x2, castor oil 250ml, 3 sesame oil 1 litre' -> [(text, qty), ...]"""
    parsed = []
    for part in items.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(.*?)\s*[xX×*]\s*(\d+)$", part)          # "COCONUT-OIL-250-ML x2"
        if m:
            parsed.append((m.group(1).strip(), int(m.group(2))))
            continue
        m = re.match(r"^(\d+)\s+(.*)$", part)                    # "3 sesame oil", but not "2 litre ..."
        if m and not QUERY_SIZE.match(part):
            parsed.append((m.group(2).strip(), int(m.group(1))))
            continue
        parsed.append((part, 1))
    return parsed

def _best_pack(hits, want, base):
    """Cheapest mix of real bottle sizes that adds up exactly to `want`; fewer bottles if prices tie."""
    options = hits[hits["in_stock"] & hits["price_pkr"].notna() & hits["base_qty"].notna()
                   & (hits["base_unit"] == base)]
    names = list(dict.fromkeys(options["name"]))
    if not names:
        return None, "no bottle sizes with prices for this product"
    if len(names) > 1:
        return None, f"matches several products ({', '.join(names[:4])}); ask which one"
    if want > MAX_PACK:
        return None, f"amount too large; the most we can build is {MAX_PACK:,} {base}"
    sizes = [(int(r["base_qty"]), int(r["price_pkr"]), r) for _, r in options.iterrows()]
    INF = float("inf")
    best = [(INF, INF)] * (want + 1)                             # (total price, number of bottles)
    pick = [None] * (want + 1)
    best[0] = (0, 0)
    for amount in range(1, want + 1):
        for i, (q, p, _) in enumerate(sizes):
            if q <= amount and best[amount - q][0] < INF:
                cand = (best[amount - q][0] + p, best[amount - q][1] + 1)
                if cand < best[amount]:
                    best[amount], pick[amount] = cand, i
    if best[want][0] == INF:
        return None, f"cannot make exactly {want:,} {base} from the available sizes"
    counts, amount = {}, want
    while amount > 0:
        i = pick[amount]
        counts[i] = counts.get(i, 0) + 1
        amount -= sizes[i][0]
    pack = sorted(((sizes[i][2], n) for i, n in counts.items()), key=lambda x: -x[0]["base_qty"])
    return pack, None

def _compute_bill(items):
    """The ONLY place where money is calculated. Returns (lines, total, problems, notes)."""
    lines, problems, notes = [], [], []

    def add_line(r, n):
        price = int(r["price_pkr"])
        lines.append((r["product_id"], _label(r), n, price, price * n))

    for text, qty in _parse_items(items):
        if not 1 <= qty <= MAX_QTY:
            problems.append(f"'{text}': quantity {qty} must be between 1 and {MAX_QTY}")
            continue
        exact = df[df["product_id"].str.upper() == text.upper()]
        if not exact.empty:
            rows = exact
        else:
            hits = _find_rows(text)
            size = _size_in_query(text)
            if size and not hits.empty and not _has_size(hits, size):
                # the customer asked for an amount (e.g. 2 litre) with no single bottle: build it in Python
                pack, problem = _best_pack(hits, *size)
                if problem:
                    problems.append(f"'{text}': {problem}")
                    continue
                for r, n in pack:
                    add_line(r, n * qty)
                notes.append(f"'{text}' has no single bottle, so it is made from "
                             + " + ".join(f"{n * qty} x {r['size']}" for r, n in pack)
                             + " (cheapest mix, fewest bottles)")
                continue
            rows = _narrow_by_size(hits, text)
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
        add_line(r, qty)
    total = sum(line[4] for line in lines)
    return lines, total, problems, notes

def _format_bill(lines, total, problems, notes=()):
    out = [f"{label} x{qty} @ Rs {price:,} = Rs {amount:,}" for _, label, qty, price, amount in lines]
    out.append(f"TOTAL: Rs {total:,}" if lines else "TOTAL: Rs 0 (no valid items)")
    out += [f"NOTE: {n}" for n in notes]
    out += [f"PROBLEM: {p}" for p in problems]
    return "\n".join(out)

def lookup_product(query):
    hits = _find_rows(query)
    if hits.empty:
        return f"NOT FOUND: '{query}' is not in the NFOS rate list."
    shown = _narrow_by_size(hits, query)
    lines = []
    for _, r in shown.head(8).iterrows():
        price = f"Rs {int(r['price_pkr']):,}" if r["in_stock"] and pd.notna(r["price_pkr"]) else "OUT OF STOCK"
        lines.append(f"{r['product_id']} | {_label(r)} | {price}")
    if len(shown) > 8:
        lines.append(f"(showing 8 of {len(shown)}; add the size to narrow it, e.g. '250ml')")
    size = _size_in_query(query)
    if size and not _has_size(hits, size):
        want, base = size
        lines.append(f"NOTE: there is no single {want:,} {base} bottle. To bill this amount, pass it to "
                     f"Calculate Bill or Save Receipt as text, e.g. '{query.strip()}'. "
                     "It builds the amount from the bottles above.")
    return "\n".join(lines)

def calculate_bill(items):
    return _format_bill(*_compute_bill(items))

W = 52
def save_receipt(items, customer_name="Walk-in Customer"):
    lines, total, problems, notes = _compute_bill(items)
    if problems or not lines:
        return "RECEIPT NOT SAVED. Fix these first:\n" + _format_bill(lines, total, problems, notes)
    customer_name = (customer_name or "Walk-in Customer").strip()[:40]
    os.makedirs(RECEIPT_DIR, exist_ok=True)
    now = datetime.now(ZoneInfo("Asia/Karachi"))       # Pakistan time, not the server's UTC
    receipt_no = now.strftime("R-%Y%m%d-%H%M%S")
    rows = [f"{label[:30]:<30}{qty:>4}{price:>8,}{amount:>10,}" for _, label, qty, price, amount in lines]
    text = "\n".join([
        "=" * W,
        "NATURE'S FRESH ORGANIC STORE".center(W),
        "CASH RECEIPT".center(W),
        f"Receipt: {receipt_no}",
        f"Date: {now:%d-%m-%Y %I:%M %p} (Pakistan time)",
        f"Customer: {customer_name}",
        "-" * W,
        f"{'Item':<30}{'Qty':>4}{'Rate':>8}{'Amount':>10}",
        *rows,
        "-" * W,
        f"{'TOTAL (Rs)':<42}{total:>10,}",
        "Prices as per the NFOS rate list (December 2026).",
        "Delivery charges, if any, are added as per shop policy.",
        "Phone 0334-5685190 | www.naturesfreshpk.com",
        "=" * W,
    ])
    path = os.path.join(RECEIPT_DIR, f"{receipt_no}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return f"Receipt saved to {path}\n{text}"

_file_reader = FileReadTool()
def read_shop_policy():
    try:
        return _file_reader.run(file_path=POLICY_FILE)
    except Exception as e:
        return f"ERROR reading policy file: {e}"

_web_search = SerperDevTool(n_results=4)
def search_market_price(query, state):
    if state["count"] >= SEARCH_LIMIT:
        return f"SEARCH LIMIT REACHED ({SEARCH_LIMIT} per request). Answer with what you already found."
    state["count"] += 1
    raw = _web_search.run(search_query=query)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return "Web results:\n" + raw[:1500]
    results = raw.get("organic", [])[:4] if isinstance(raw, dict) else []
    if not results:
        return f"No web results for '{query}'."
    lines = [f"- {r.get('title', '')}\n  {r.get('link', '').split('?')[0]}\n  {r.get('snippet', '')}"
             for r in results]
    return "Web results (snippets can be old; prices may have changed):\n" + "\n".join(lines)

def compare_sizes(product):
    hits = _find_rows(product)
    hits = hits[hits["in_stock"] & hits["base_qty"].notna() & hits["price_pkr"].notna()]
    if hits.empty:
        return f"NOT FOUND: no sizes with prices for '{product}' in the NFOS rate list."
    out = []
    for name, group in list(hits.groupby("name", sort=False))[:3]:
        g = group.assign(per100=group["price_pkr"].astype(float) / group["base_qty"] * 100)
        g = g.sort_values("per100", kind="stable")
        unit, best = g["base_unit"].iloc[0], g["per100"].min()
        out.append(f"{name}:")
        for r in g.itertuples():
            tag = "  <- BEST VALUE" if abs(r.per100 - best) < 0.01 else ""
            out.append(f"  {r.product_id} | {r.size or r.name} | Rs {int(r.price_pkr):,} | "
                       f"Rs {r.per100:,.0f} per 100 {unit}{tag}")
        n_best = int((abs(g["per100"] - best) < 0.01).sum())
        if n_best > 1:
            out.append(f"  Note: {n_best} sizes cost the same per 100 {unit}; a bigger bottle is NOT cheaper per {unit}.")
    return "\n".join(out)

# 5) Agent: built fresh for every question, with its own tool log (users never share state)
BACKSTORY = (
    "You are a careful shop assistant at Nature's Fresh Organic Store (NFOS) in Islamabad, a shop of "
    "cold-pressed oils, herbs, spices, dry fruits and kitchen items. You follow these rules strictly:\n"
    "1. Never invent a product, price or total. Every number you write must come from a tool result.\n"
    "2. For any bill use Calculate Bill, or Save Receipt if the customer wants a receipt. You may pass items "
    "as text with name, size and quantity (for example 'coconut oil 250ml x2'); use Lookup Product first only "
    "when a name is unclear. Use these tools even if some items are NOT FOUND or OUT OF STOCK. "
    "Never multiply or add numbers yourself.\n"
    "3. If a tool returns NOT FOUND, OUT OF STOCK or PROBLEM, tell the customer clearly and do not guess.\n"
    "4. If a name matches several different products, show the options and ask which one they want. "
    "If the customer asks for an amount that is not a bottle size (for example 2 litre), do NOT ask: pass "
    "that amount as text (for example 'coconut oil 2 litre'); the tool builds it from real bottles. "
    "Then tell the customer which bottles were used.\n"
    "5. If the customer asks for a receipt, call Save Receipt directly: it calculates the bill itself, so do "
    "not call Calculate Bill first. Never save a receipt unless the customer asks for one or confirms an order.\n"
    "6. Use Compare Sizes when the customer asks which size is cheaper or better value.\n"
    "7. Use Read Shop Policy for price validity, grinding, contact, location, delivery, returns or payment. "
    "If a policy line says SAMPLE, tell the customer to confirm it with the shop.\n"
    "8. Use Search Market Price only when the customer asks to compare with other shops; say that web "
    "prices can be outdated or for a different size, and share the source link.\n"
    "9. If delivery applies, show the item total and the delivery charge as separate lines; "
    "do not add them together yourself.\n"
    "10. Reply in the same language as the customer: English, or Roman Urdu in Latin letters. "
    "Never use Urdu or Arabic script. Keep it short and clear.\n"
    "11. For questions unrelated to the shop, politely say you can only help with NFOS products and orders."
)

def build_agent(log, state):
    def _log(name, args, result):
        log.append({"tool": name, "input": args, "output": result})
        return result

    @tool("Lookup Product")
    def tool_lookup_product(query: str) -> str:
        """Look up products in the NFOS rate list (built from the shop's PDF) by English name, Urdu name
        or product_id. Include the size if the customer gave one, e.g. 'coconut oil 250ml'.
        Returns 'product_id | name size | price' or OUT OF STOCK. Use it for price or availability
        questions, or when a product name is unclear. The only argument is 'query'."""
        result = lookup_product(query)
        if result.startswith("NOT FOUND"):
            result += " Do not search again with another spelling; tell the customer it is not available."
        return _log("Lookup Product", query, result)

    @tool("Calculate Bill")
    def tool_calculate_bill(items: str) -> str:
        """Calculate the exact bill in Python. items = comma-separated product_ids or names with size and
        quantity, e.g. 'coconut oil 250ml x2, CASTOR-OIL-250-ML x1'. For an amount with no single bottle,
        write the amount, e.g. 'coconut oil 2 litre'; the tool builds it from real bottles. Always use this
        for any total; never add or multiply numbers yourself. It reports NOTE and PROBLEM lines."""
        return _log("Calculate Bill", items, calculate_bill(items))

    @tool("Save Receipt")
    def tool_save_receipt(items: str, customer_name: str = "Walk-in Customer") -> str:
        """Save a receipt file for an order. It calculates the bill itself, so you do not need Calculate
        Bill first. Use ONLY when the customer asks for a receipt or to place or confirm an order.
        items uses the same format as Calculate Bill. Returns the file path and the receipt text."""
        return _log("Save Receipt", f"{items} | {customer_name}", save_receipt(items, customer_name))

    @tool("Read Shop Policy")
    def tool_read_shop_policy(topic: str = "all") -> str:
        """Read the shop policy file: price validity, grinding charges, contact, location, delivery,
        returns and payment. Use it for any of these questions. The only argument is 'topic':
        'prices', 'grinding', 'contact', 'location', 'delivery', 'returns', 'payment' or 'all'."""
        text = read_shop_policy()
        topic = (topic or "all").strip().lower()
        if topic != "all":
            lines = [line for line in text.splitlines() if topic in line.lower()]
            if lines:
                text = "\n".join(lines)
        return _log("Read Shop Policy", topic, text)

    @tool("Search Market Price")
    def tool_search_market_price(query: str) -> str:
        """Search Google for current market prices of a product in Pakistan (max 2 searches per request).
        Use ONLY when the customer asks to compare our price with the market or other shops.
        The only argument is 'query', e.g. 'coconut oil 250ml price Pakistan'."""
        return _log("Search Market Price", query, search_market_price(query, state))

    @tool("Compare Sizes")
    def tool_compare_sizes(product: str) -> str:
        """Compare all sizes of one product by price per 100 ml or 100 g (calculated in Python) and mark
        the BEST VALUE size. Use it when the customer asks which size is cheaper or better value, or
        whether to buy a big bottle or small ones. The only argument is 'product', e.g. 'sesame oil'."""
        return _log("Compare Sizes", product, compare_sizes(product))

    return Agent(
        role="NFOS Smart Shop Assistant",
        goal=("Help customers with prices, stock, exact bills, receipts, size comparisons, shop policy "
              "and market price comparisons, using the right tools and never guessing."),
        backstory=BACKSTORY,
        tools=[tool_lookup_product, tool_calculate_bill, tool_save_receipt,
               tool_read_shop_policy, tool_search_market_price, tool_compare_sizes],
        llm=LLM(model=MODEL, temperature=0.2),
        max_iter=8, max_rpm=3, allow_delegation=False, memory=False, verbose=False,
    )

AMOUNT = re.compile(r"(?:Rs\.?|PKR)\s*(\d[\d,]*)|(\d[\d,]*)\s*(?:rupees|PKR)", re.IGNORECASE)

def make_number_guardrail(log):
    """Code guarantee: every rupee amount in the answer must come from a tool result."""
    def check(output):
        tool_text = " ".join(c["output"] for c in log)
        allowed = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", tool_text)}
        found = {a.replace(",", "") for pair in AMOUNT.findall(output.raw) for a in pair if a}
        missing = sorted(found - allowed)
        if missing:
            return (False, f"These amounts are not in any tool result: {', '.join(missing)}. "
                           "Use Calculate Bill or Save Receipt for every total (even if some items were "
                           "NOT FOUND), do not add delivery yourself, and copy numbers exactly.")
        return (True, output.raw)
    return check

def _retry_wait(e):
    text = f"{type(e).__name__} {e}".lower()
    if "ratelimit" in text or "rate limit" in text or "rate_limit" in text:
        return 60
    if "tool_use_failed" in text or "tool call validation failed" in text:
        return 10
    return None

def ask(request, attempts=3):
    """Run one customer request. Returns (answer, tool_log)."""
    for attempt in range(1, attempts + 1):
        log, state = [], {"count": 0}
        agent = build_agent(log, state)
        task = Task(
            description=(f"Customer request: {request}\n\n"
                         "Decide which tools you need, use them, and then reply to the customer."),
            expected_output=("A short, clear reply in the customer's language. For a bill, list each item line "
                             "exactly as Calculate Bill or Save Receipt returned it, then the total. Every price "
                             "and total is copied exactly from a tool result. Mention any problems, and include "
                             "the receipt file path if a receipt was saved."),
            agent=agent,
            guardrail=make_number_guardrail(log),
            guardrail_max_retries=2,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        try:
            return crew.kickoff().raw, log
        except Exception as e:
            wait = _retry_wait(e)
            if attempt < attempts and wait:
                time.sleep(wait)
                continue
            raise

# 6) Receipt as an image: pure Python (Pillow), no AI and no extra cost
FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"]

@st.cache_resource
def receipt_font(size=18):
    for path in FONT_PATHS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)       # monospace keeps the columns straight
    return ImageFont.load_default()

@st.cache_data
def receipt_png(text):
    """Draw the receipt text on a white image and return PNG bytes."""
    font = receipt_font()
    lines = text.splitlines()
    left, top, line_h = 30, 30, 26
    try:
        width = max(int(font.getlength(line)) for line in lines)
    except Exception:
        width = 11 * max(len(line) for line in lines)
    img = Image.new("RGB", (width + 2 * left, top * 2 + line_h * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((left, top + i * line_h), line, fill="black", font=font)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def show_receipt(text, name, key_prefix):
    png = receipt_png(text)
    with st.expander("Receipt preview", expanded=True):
        st.image(png)
    col1, col2 = st.columns(2)
    col1.download_button("Download receipt (PNG)", png, file_name=name.replace(".txt", ".png"),
                         mime="image/png", key=f"{key_prefix}-png-{name}")
    col2.download_button("Download receipt (TXT)", text, file_name=name, key=f"{key_prefix}-txt-{name}")

# 7) User interface
with st.sidebar:
    st.header("NFOS Smart Shop Assistant")
    st.caption("One AI agent with 6 tools. Prices come from the shop's December 2026 rate list; "
               "every total is calculated in Python, never by the AI.")
    st.subheader("Try an example")
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}"):
            st.session_state.pending = ex
    st.caption(f"Questions used: {st.session_state.get('questions_used', 0)} of {MAX_QUESTIONS} in this session")
    with st.expander("Browse the rate list"):
        f = st.text_input("Filter", placeholder="e.g. oil, badam, honey")
        view = df if not f else df[SEARCH_TEXT.str.contains(f.strip().lower(), regex=False)]
        st.dataframe(view[["product_id", "name", "size", "price_pkr", "in_stock"]], hide_index=True)
    with st.expander("Data issues found in the PDF"):
        st.text(open(ISSUES_FILE, encoding="utf-8").read() if os.path.exists(ISSUES_FILE) else "No issues file.")

st.title("NFOS Smart Shop Assistant")
st.caption("Ask about prices, stock, bills and receipts, bottle sizes, shop policy or market prices. "
           "Each question is answered on its own.")

missing = [k for k in ("GROQ_API_KEY", "SERPER_API_KEY") if not os.environ.get(k)]
if missing:
    st.error(f"Missing secrets: {', '.join(missing)}. Add them in the app's Settings -> Secrets.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("tools"):
            st.caption("Tools used: " + " -> ".join(m["tools"]))
        if m.get("receipt"):
            show_receipt(m["receipt"], m["receipt_name"], key_prefix="old")

question = st.chat_input("Ask the shop assistant...") or st.session_state.pop("pending", None)
if question:
    question = question.strip()[:MAX_CHARS]
    if st.session_state.get("questions_used", 0) >= MAX_QUESTIONS:
        st.warning("This session has used all its questions. Refresh the page to start again.")
        st.stop()
    st.session_state.questions_used = st.session_state.get("questions_used", 0) + 1
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("The agent is choosing its tools...", expanded=False) as status:
            try:
                answer, log = ask(question)
                status.update(label="Done", state="complete")
            except Exception as e:
                answer, log = (f"Sorry, something went wrong ({type(e).__name__}). "
                               "Please try again in a minute."), []
                status.update(label="Failed", state="error")
        st.markdown(answer)
        tools_used = [c["tool"] for c in log]
        if tools_used:
            st.caption("Tools used: " + " -> ".join(tools_used))
            with st.expander("See every tool call"):
                for c in log:
                    st.markdown(f"**{c['tool']}**, input: `{c['input']}`")
                    st.code(c["output"][:800])
        receipt, receipt_name = None, None
        for c in log:
            if c["tool"] == "Save Receipt" and c["output"].startswith("Receipt saved to"):
                first_line, _, receipt = c["output"].partition("\n")
                receipt_name = os.path.basename(first_line.replace("Receipt saved to", "").strip())
        if receipt:
            show_receipt(receipt, receipt_name, key_prefix="new")
    st.session_state.messages.append({"role": "assistant", "content": answer, "tools": tools_used,
                                      "receipt": receipt, "receipt_name": receipt_name})
