# ==============================================================================
# DAY 8: AN AI WORKFORCE WITH A SUPERVISOR
#
# Install required packages in VS Code (.venv) or Colab before running:
#   pip install -U langchain langchain-groq langgraph langchain-core chromadb python-dotenv pydantic
#
# Combines and extends Days 5, 6, and 7:
# - Day 5: RAG FAQ search (ChromaDB PersistentClient + keyword fallback)
# - Day 6: LangGraph multi-agent architecture & structured classification
# - Day 7: VS Code .env setup, Pydantic Order baton, InMemorySaver checkpoints,
#          and Human-in-the-Loop interrupt() / Command(resume=...) owner approval
# - Day 8: 3 Specialist Roles (Marketing, Sales & Support, Operations) managed
#          by a Hub-and-Spoke Supervisor (code rules first, LLM judgement second),
#          recursion_limit fuse (GraphRecursionError), Invoice generation, and team.log.
# ==============================================================================

import csv
import json
import logging
import os
import uuid
from typing import Literal, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from langgraph.errors import GraphRecursionError

try:
    import chromadb
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False


# ==============================================================================
# 1. LOGGING & ENVIRONMENT SETUP (VS CODE .env + GOOGLE COLAB SECRETS)
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler("team.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("team")


def load_api_key() -> str:
    """Load Groq API key from .env (VS Code) or Colab Secrets without logging it."""
    load_dotenv()
    key = (
        os.environ.get("GROQ_API_KEY")
        or os.environ.get("agent1")
        or os.environ.get("agent")
    )

    if not key:
        try:
            from google.colab import userdata
            key = (
                userdata.get("agent1")
                or userdata.get("GROQ_API_KEY")
                or userdata.get("agent")
            )
        except Exception:
            key = None

    if not key:
        raise ValueError(
            "Groq API key not found. Set GROQ_API_KEY or agent1 in .env or Colab Secrets."
        )

    os.environ["GROQ_API_KEY"] = key
    return key


load_api_key()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)


# ==============================================================================
# 2. TOOLS LAYER (MENU, HOURS, RAG FAQS & ORDER CSV STORAGE)
# ==============================================================================

MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80,
}

HOURS = {
    "Mon-Sat": "9 am to 8 pm",
    "Sunday": "10 am to 6 pm",
}

FAQS = {
    "delivery": "We deliver within 5 km of the bakery. Delivery is Rs 50, free for orders above Rs 1,000.",
    "payment": "We accept UPI and cash. Orders above Rs 1,000 need a 50% advance by UPI.",
    "cancellation": "Cancellation is free up to 12 hours before pickup. After that, the advance is not refunded.",
    "photo_cake": "Photo cakes and custom designs need 48 hours' notice.",
    "notice": "Regular orders need 24 hours' notice.",
    "eggless": "All our cakes have eggless versions at the same price.",
    "allergens": "Plum cake contains nuts and dried fruit. Cupcakes and chocolate cake are nut-free.",
    "storage": "Keep cakes in the fridge and eat them within 3 days.",
    "message": "A message on the cake is free, up to 20 letters.",
    "candles": "Candles are free with every cake.",
    "discounts": "Bulk-order discounts need the owner's approval.",
    "pickup": "Pickup is during opening hours: Monday to Saturday 9 am to 8 pm, Sunday 10 am to 6 pm.",
}

faq_collection = None
if HAS_CHROMADB:
    try:
        os.makedirs("data/chroma", exist_ok=True)
        chroma_client = chromadb.PersistentClient(path="data/chroma")
        faq_collection = chroma_client.get_or_create_collection(name="sweet_crumbs_faq")
        faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))
    except Exception:
        faq_collection = None


def save_order(order: dict, path: str = "data/orders.csv") -> None:
    """Append one owner-approved order to the local CSV ledger."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    is_new = not os.path.exists(path)
    fields = ["name", "item", "qty", "date", "eggless", "total"]
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow({k: order.get(k) for k in fields})


@tool
def get_price(item: str) -> str:
    """Get the listed price for a cake item on the Sweet Crumbs menu."""
    key = item.lower().strip().rstrip("s")
    for menu_item, price in MENU.items():
        if key in menu_item or menu_item in key:
            return f"{menu_item.title()}: Rs {price}"
    return f"Item not found. Available items: {', '.join(MENU.keys())}."


@tool
def is_open() -> str:
    """Get Sweet Crumbs Home Bakery opening hours."""
    return f"Opening hours: Mon-Sat {HOURS['Mon-Sat']}, Sunday {HOURS['Sunday']}."


@tool
def search_faq(question: str) -> str:
    """Search Sweet Crumbs policies: delivery, payment, cancellation,
    photo cakes, allergens, storage, candles, discounts, and pickup timings.
    """
    if faq_collection is not None:
        results = faq_collection.query(query_texts=[question], n_results=3)
        docs = results.get("documents", [[]])[0]
        if docs:
            return "\n".join(docs)

    q_words = set(question.lower().split())
    scored = []
    for k, text in FAQS.items():
        score = sum(1 for w in q_words if w in text.lower() or w in k.lower())
        if score > 0:
            scored.append((score, text))
    scored.sort(key=lambda x: x[0], reverse=True)
    return "\n".join(text for _, text in scored[:3]) if scored else "No matching policy found."


# ==============================================================================
# 3. ROLE CARDS & AGENT NODES (MARKETING, SALES & SUPPORT, OWNER, OPERATIONS)
# ==============================================================================

class Order(BaseModel):
    """Checked order baton written by Sales & Support."""
    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Menu item")
    qty: int = Field(description="Quantity ordered", ge=1)
    date: str = Field(description="Pickup date as the customer said it")
    eggless: bool = Field(description="True if the customer asked for eggless")


class OrderCheck(BaseModel):
    """Completeness guard: only emit an Order when all required fields are present."""
    complete: bool = Field(
        description="True only if customer name, valid menu item, quantity >= 1, and pickup date are ALL given"
    )
    order: Optional[Order] = Field(
        default=None,
        description="Fill only when complete is true"
    )


SALES_PROMPT = """
You are Sales & Support for Sweet Crumbs Home Bakery.
Use get_price, is_open and search_faq; never guess prices or policies.
If the customer wants to order, make sure you have name, item (plum cake, chocolate cake, or cupcake),
quantity, pickup date, and eggless preference; ask politely for anything missing or unavailable.
When an order is complete, tell them the total and that the owner will confirm it.
Keep replies under 60 words.
"""

sales_agent = create_agent(
    model=llm,
    tools=[get_price, is_open, search_faq],
    system_prompt=SALES_PROMPT
)
checker = llm.with_structured_output(OrderCheck)


def sales(state: dict) -> dict:
    """Sales & Support: answers questions and prepares checked orders (only writer of 'order')."""
    result = sales_agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    update = {
        "reply": result["messages"][-1].content,
        "done": state.get("done", []) + ["sales"]
    }

    try:
        check = checker.invoke([
            (
                "system",
                "Check if the message contains a complete valid cake order (name, menu item "
                "from plum cake/chocolate cake/cupcake, quantity >= 1, and pickup date). "
                "If not, set complete=False and order=None."
            ),
            ("human", state["message"])
        ])
        if check.complete and check.order:
            o = check.order.model_dump()
            o["total"] = MENU[o["item"]] * o["qty"]
            update["order"] = o
    except Exception:
        pass

    log.info("sales: order=%s", update.get("order"))
    return update


def marketing(state: dict) -> dict:
    """Marketing: drafts promotional posts for owner review (only writer of 'post')."""
    post = llm.invoke([
        (
            "system",
            "You write short, warm Instagram posts for Sweet Crumbs Home Bakery. "
            "Under 40 words. Never invent prices or offers the owner didn't give."
        ),
        ("human", state["message"])
    ]).content

    log.info("marketing: draft post written")
    return {
        "post": post,
        "reply": "Draft post for you to review:\n" + post,
        "done": state.get("done", []) + ["marketing"]
    }


def owner_approval(state: dict) -> dict:
    """Human-in-the-loop gate: pauses before saving/invoicing (only writer of 'approved')."""
    decision = interrupt({"question": "Approve this order?", "order": state["order"]})
    approved = str(decision).strip().lower() in ("yes", "y")
    log.info("owner_approval: approved=%s", approved)
    return {"approved": approved}


def operations(state: dict) -> dict:
    """Operations: saves approved orders and issues invoice (only writer of 'invoice')."""
    o = state["order"]
    save_order(o)
    invoice = (
        f"INVOICE · Sweet Crumbs Home Bakery\n"
        f"{o['name']} · {o['qty']} x {o['item']}"
        f"{' (eggless)' if o['eggless'] else ''} · pickup {o['date']}\n"
        f"Total: Rs {o['total']}"
    )
    log.info("operations: saved and invoiced Rs %s", o["total"])
    return {
        "invoice": invoice,
        "reply": f"Confirmed, {o['name']}!\n{invoice}",
        "done": state.get("done", []) + ["operations"]
    }


def decline(state: dict) -> dict:
    """Decline step when the owner says no."""
    log.info("decline: owner said no")
    return {
        "reply": "Sorry, we can't confirm this order right now. The owner will contact you shortly.",
        "done": state.get("done", []) + ["decline"]
    }


# ==============================================================================
# 4. SHARED-STATE CONTRACT, SUPERVISOR & WORKFLOW GRAPH
# ==============================================================================

class TeamState(TypedDict, total=False):
    message: str      # written by: app           read by: supervisor, sales, marketing
    reply: str        # written by: active node   read by: app
    order: dict       # written by: sales ONLY    read by: owner_approval, operations
    approved: bool    # written by: owner ONLY    read by: supervisor, after_approval
    invoice: str      # written by: ops ONLY      read by: app
    post: str         # written by: marketing     read by: app / owner
    done: list        # updated by: each worker   read by: supervisor
    next: str         # written by: supervisor    read by: route edge


class Decision(BaseModel):
    """Supervisor routing decision with logged reasoning."""
    next: Literal["marketing", "sales", "operations", "FINISH"]
    reason: str = Field(description="One short reason for choosing this worker or FINISH")


SUPERVISOR_PROMPT = """
You manage the Sweet Crumbs team. Choose who works next.
- marketing: the OWNER asks for a post, offer or promotion text (messages starting "Owner:").
- sales: a CUSTOMER asks a question or wants to order.
- operations: a complete order exists (has_order is true) and hasn't been processed yet.
- FINISH: the request has been fully handled.
Each worker acts at most once per request.
"""

decider = llm.with_structured_output(Decision)


def supervisor(state: TeamState) -> dict:
    """Hub coordinator: hard code rules first (instant, free), model judgement second."""
    done = state.get("done", [])

    if "approved" in state:
        nxt, why = "FINISH", "order handled"
    elif "marketing" in done:
        nxt, why = "FINISH", "post drafted"
    elif "sales" in done and not state.get("order"):
        nxt, why = "FINISH", "customer answered"
    elif state.get("order") and "operations" not in done and "decline" not in done:
        nxt, why = "operations", "complete order ready for approval and operations"
    else:
        summary = {
            "message": state["message"],
            "done": done,
            "has_order": "order" in state
        }
        d = decider.invoke([
            ("system", SUPERVISOR_PROMPT),
            ("human", json.dumps(summary))
        ])
        nxt, why = d.next, d.reason

    log.info("supervisor -> %s (%s)", nxt, why)
    return {"next": nxt}


def route(state: TeamState) -> str:
    return state["next"]


def after_approval(state: TeamState) -> str:
    return "operations" if state["approved"] else "decline"


builder = StateGraph(TeamState)

for node_name, node_fn in [
    ("supervisor", supervisor),
    ("sales", sales),
    ("marketing", marketing),
    ("owner_approval", owner_approval),
    ("operations", operations),
    ("decline", decline),
]:
    builder.add_node(node_name, node_fn)

builder.add_edge(START, "supervisor")

builder.add_conditional_edges(
    "supervisor",
    route,
    {
        "sales": "sales",
        "marketing": "marketing",
        "operations": "owner_approval",   # operations ALWAYS passes through owner_approval first
        "FINISH": END
    }
)

builder.add_conditional_edges(
    "owner_approval",
    after_approval,
    {
        "operations": "operations",
        "decline": "decline"
    }
)

# Hub-and-spoke: every worker returns control to the supervisor
for worker in ["sales", "marketing", "operations", "decline"]:
    builder.add_edge(worker, "supervisor")

graph = builder.compile(checkpointer=InMemorySaver())


# ==============================================================================
# 5. EXECUTION HARNESS, AUTOMATED SIGN-OFF TESTS & INTERACTIVE TERMINAL
# ==============================================================================

def run_turn(msg: str, owner_decision: str | None = None) -> dict:
    """Invoke the supervisor graph with a recursion_limit fuse and interrupt handling."""
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "recursion_limit": 15
    }
    try:
        result = graph.invoke({"message": msg, "done": []}, config)
        if "__interrupt__" in result:
            o = result["__interrupt__"][0].value["order"]
            print(
                f"OWNER, approve? {o['name']} · {o['qty']} x {o['item']} · "
                f"{o['date']} · eggless={o['eggless']} · Rs {o['total']}"
            )
            ans = owner_decision if owner_decision is not None else input("yes / no: ")
            if owner_decision is not None:
                print(f"yes / no: {ans}")
            result = graph.invoke(Command(resume=ans), config)
        return result
    except GraphRecursionError:
        log.warning("GraphRecursionError triggered at recursion_limit=15")
        return {
            "reply": "Sorry, that took longer than expected. The owner will reply personally."
        }


def run_signoff_tests() -> None:
    """Run the 5 Day 8 multi-agent sign-off scenarios end-to-end."""
    print("=" * 60)
    print("DAY 8 MULTI-AGENT SIGN-OFF VERIFICATION")
    print("=" * 60)

    scenarios = [
        ("1. Policy FAQ", "Do you deliver?", None),
        ("2. Complete Order (Approved)", "I'm Ravi, 2 eggless plum cakes for 24 Dec", "yes"),
        ("3. Complete Order (Declined)", "I'm Sravani, 2 eggless plum cakes for 24 Dec", "no"),
        ("4. Owner Marketing Post", "Owner: write a Diwali post for our plum cakes", None),
        ("5. Unsupported Item", "3 donuts for Friday", None),
    ]

    for label, message, decision in scenarios:
        print(f"\n[{label}] Input: {message}")
        res = run_turn(message, owner_decision=decision)
        print("Bot:", res.get("reply"))


def run_interactive_cli() -> None:
    """Interactive terminal loop for VS Code or Colab."""
    print("\n" + "=" * 60)
    print("Type a customer message, or start with 'Owner:' for owner requests. 'quit' to stop.")
    print("=" * 60)

    while True:
        try:
            msg = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not msg or msg.lower() == "quit":
            break

        try:
            res = run_turn(msg)
            print("Bot:", res.get("reply"))
        except Exception:
            log.exception("error during turn")
            print("Bot: Sorry, something went wrong. Please try again.")


if __name__ == "__main__":
    print("Sweet Crumbs Day 8 Supervisor Workforce ready!")
    run_signoff_tests()
    run_interactive_cli()
