# ==============================================================================
# DAY 7: VS CODE, HAND-OFFS AND OWNER APPROVAL
#
# Install required packages in VS Code (.venv) or Colab before running:
#   pip install -U langchain langchain-groq langgraph langchain-core chromadb python-dotenv pydantic
#
# Combines Day 5 (RAG FAQ search), Day 6 (LangGraph Router + Specialist Agents),
# and Day 7 (VS Code .env setup, Pydantic Hand-off, InMemorySaver Checkpoints,
# Human-in-the-Loop interrupt/Command resume, and Operations CSV saving).
# ==============================================================================

import csv
import os
import uuid
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

# Optional ChromaDB vector search (from Day 5); falls back cleanly if unavailable
try:
    import chromadb
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False


# ==============================================================================
# 1. ENVIRONMENT SETUP (SUPPORTS BOTH VS CODE .env AND GOOGLE COLAB SECRETS)
# ==============================================================================

def load_api_key() -> str:
    """Load Groq API key from .env (VS Code) or Google Colab Secrets."""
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
            "Groq API key not found. Set GROQ_API_KEY or agent1 in your .env file "
            "(VS Code) or Colab Secrets."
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
# 2. MENU, KNOWLEDGE BASE (DAY 5 RAG) & CSV STORAGE (DAY 7 TOOLS)
# ==============================================================================

MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80,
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

# Build ChromaDB collection if chromadb is installed
faq_collection = None
if HAS_CHROMADB:
    try:
        chroma_client = chromadb.Client()
        faq_collection = chroma_client.get_or_create_collection(name="sweet_crumbs_faq")
        faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))
    except Exception:
        faq_collection = None


def save_order(order: dict, path: str = "data/orders.csv") -> None:
    """Append one owner-approved order to the local CSV file."""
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


# ==============================================================================
# 3. TOOLS FOR SPECIALIST AGENTS (SUPPORTING DAY 5 & DAY 6)
# ==============================================================================

@tool
def search_faq(query: str) -> str:
    """Search Sweet Crumbs bakery policies: delivery, payment, cancellation,
    photo cakes, allergens, storage, candles, discounts, and pickup timings.
    """
    if faq_collection is not None:
        results = faq_collection.query(query_texts=[query], n_results=3)
        docs = results.get("documents", [[]])[0]
        if docs:
            return "\n".join(docs)

    q_words = set(query.lower().split())
    scored = []
    for key, text in FAQS.items():
        score = sum(1 for w in q_words if w in text.lower() or w in key.lower())
        if score > 0:
            scored.append((score, text))
    scored.sort(key=lambda x: x[0], reverse=True)
    return "\n".join(text for _, text in scored[:3]) if scored else "No matching policy found."


@tool
def get_price(cake_name: str) -> str:
    """Get the price for a specific cake item on the Sweet Crumbs menu."""
    item = cake_name.lower().strip().rstrip("s")
    for menu_item, price in MENU.items():
        if item in menu_item or menu_item in item:
            return f"{menu_item.title()}: Rs {price}"
    return f"Item not found. Menu items: {', '.join(MENU.keys())}."


@tool
def is_open() -> str:
    """Check Sweet Crumbs Home Bakery opening hours."""
    return "Sweet Crumbs is open Monday to Saturday 9 am to 8 pm, Sunday 10 am to 6 pm."


FAQ_PROMPT = """
You are the FAQ assistant for Sweet Crumbs Home Bakery.
Use search_faq for policies, get_price for cake prices, and is_open for opening hours.
Never invent prices or policies. If the answer isn't found, say: "I'll check with the owner."
Keep answers concise (under 50 words).
"""

faq_agent = create_agent(
    model=llm,
    tools=[search_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT
)


# ==============================================================================
# 4. HAND-OFF MODELS & LANGGRAPH STATE
# ==============================================================================

class Intent(BaseModel):
    """Router classification label."""
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order: customer wants to place or book a cake order; "
            "faq: customer asks about prices, timings or bakery policies; "
            "other: greetings or unrelated messages"
        )
    )


class Order(BaseModel):
    """Validated order baton passed from Sales & Support to Owner & Operations."""
    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Menu item")
    qty: int = Field(description="How many items ordered", ge=1)
    date: str = Field(description="Pickup date as stated by the customer")
    eggless: bool = Field(description="True if customer asked for eggless")


class BakeryState(TypedDict, total=False):
    message: str
    intent: str
    order: dict | None
    approved: bool
    reply: str


classifier = llm.with_structured_output(Intent)
extractor = llm.with_structured_output(Order)


# ==============================================================================
# 5. WORKFLOW NODES & APPROVAL GRAPH (SALES -> OWNER APPROVAL -> OPERATIONS)
# ==============================================================================

def classify(state: BakeryState) -> dict:
    """Route incoming message to faq, order, or other."""
    result = classifier.invoke(state["message"])
    return {"intent": result.intent}


def answer_faq(state: BakeryState) -> dict:
    """Handle FAQ/price/timing questions using the Day 6 specialist FAQ agent."""
    result = faq_agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    return {"reply": result["messages"][-1].content}


def other(state: BakeryState) -> dict:
    """Handle greetings and out-of-scope chat."""
    return {
        "reply": "Hello from Sweet Crumbs! I can help with cakes, prices, orders, and our policies."
    }


def sales(state: BakeryState) -> dict:
    """Sales & Support: validate draft order with Pydantic and compute total."""
    try:
        order = extractor.invoke(state["message"])
        total = MENU[order.item] * order.qty
        return {"order": {**order.model_dump(), "total": total}}
    except Exception:
        return {
            "order": None,
            "reply": (
                "Sorry, I couldn't read a complete valid order. "
                "Please provide your name, menu item (plum cake, chocolate cake, or cupcake), "
                "quantity, and pickup date."
            )
        }


def owner_approval(state: BakeryState) -> dict:
    """Human-in-the-loop pause: wait for owner yes/no before any order is saved."""
    decision = interrupt({"question": "Approve this order?", "order": state["order"]})
    return {"approved": str(decision).strip().lower() in ("yes", "y")}


def operations(state: BakeryState) -> dict:
    """Operations: persist owner-approved order to CSV and confirm."""
    o = state["order"]
    save_order(o)
    return {
        "reply": (
            f"Confirmed, {o['name']}! {o['qty']} x {o['item']} "
            f"(eggless={o['eggless']}) for {o['date']}, Rs {o['total']}."
        )
    }


def decline(state: BakeryState) -> dict:
    """Polite rejection when the owner declines an order."""
    return {
        "reply": "Sorry, we can't confirm this order right now. The owner will contact you shortly."
    }


def route_intent(state: BakeryState) -> str:
    return state["intent"]


def after_sales(state: BakeryState) -> str:
    return "owner_approval" if state.get("order") else END


def after_approval(state: BakeryState) -> str:
    return "operations" if state.get("approved") else "decline"


builder = StateGraph(BakeryState)

builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("other", other)
builder.add_node("sales", sales)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route_intent,
    {"faq": "faq", "order": "sales", "other": "other"}
)
builder.add_edge("faq", END)
builder.add_edge("other", END)
builder.add_conditional_edges(
    "sales",
    after_sales,
    {"owner_approval": "owner_approval", END: END}
)
builder.add_conditional_edges(
    "owner_approval",
    after_approval,
    {"operations": "operations", "decline": "decline"}
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

# Checkpointer is required so interrupt() can pause and Command(resume=...) can continue
graph = builder.compile(checkpointer=InMemorySaver())


# ==============================================================================
# 6. GRAPH EXECUTION HELPERS, AUTOMATED DEMO & INTERACTIVE CLI
# ==============================================================================

def run_turn(msg: str, owner_decision: str | None = None) -> dict:
    """Run one customer message through the graph, optionally supplying simulated approval."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"message": msg}, config)

    if "__interrupt__" in result:
        order = result["__interrupt__"][0].value["order"]
        prompt_line = (
            f"OWNER, approve? {order['name']} · {order['qty']} x {order['item']} · "
            f"{order['date']} · eggless={order['eggless']} · Rs {order['total']}"
        )
        print(prompt_line)

        if owner_decision is None:
            answer = input("yes / no: ")
        else:
            answer = owner_decision
            print(f"yes / no: {answer}")

        result = graph.invoke(Command(resume=answer), config)

    return result


def run_demo_tests() -> None:
    """Run automated verification across FAQ, Greeting, Approve, Decline, and Invalid order."""
    print("=" * 60)
    print("DAY 7 AUTOMATED VERIFICATION SUITE")
    print("=" * 60)

    demos = [
        ("FAQ Query", "Do you deliver? Also how much is a plum cake?", None),
        ("Greeting", "Good morning!", None),
        ("Valid Order (Approved)", "I'm Ravi, 2 eggless plum cakes for 24 Dec", "yes"),
        ("Valid Order (Declined)", "Hi I'm Sravani, 5 cupcakes for Friday", "no"),
        ("Invalid Item", "3 donuts for Friday", None),
    ]

    for label, message, simulated_decision in demos:
        print(f"\n[{label}] Customer: {message}")
        try:
            res = run_turn(message, owner_decision=simulated_decision)
            print("Bot:", res.get("reply"))
        except Exception as e:
            print("Error:", e)


def run_interactive_cli() -> None:
    """Run interactive terminal loop for VS Code or Colab."""
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE (Type 'quit' to stop)")
    print("=" * 60)

    while True:
        try:
            msg = input("\nCustomer (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive mode.")
            break

        if not msg or msg.lower() == "quit":
            break

        try:
            result = run_turn(msg)
            print("Bot:", result.get("reply"))
        except Exception as e:
            print("Bot: Sorry, I couldn't process that message.")
            print("   (error:", e, ")")


if __name__ == "__main__":
    print("Sweet Crumbs Day 7 Workflow compiled successfully!")
    run_demo_tests()
    run_interactive_cli()
