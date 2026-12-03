# ==============================================================================
# DAY 7: VS CODE, HAND-OFFS AND MANAGER APPROVAL (CAR SHOWROOM EDITION)
#
# Install required packages in VS Code (.venv) or Colab before running:
#   pip install -U langchain langchain-groq langgraph langchain-core chromadb python-dotenv pydantic
#
# Extends Days 1–6 (Car Showroom Assistant):
# - VS Code .env + Colab Secrets compatibility
# - Reuses Day 5 SHOWROOM_FAQS (ChromaDB + fallback) and Day 6 FAQ Router
# - Splits Enquiry handling into Sales & Support -> Showroom Manager Approval -> Operations
# - Validates CarEnquiry + fuel compatibility via Pydantic before interrupting manager
# - Uses InMemorySaver checkpointer + interrupt() / Command(resume=...)
# - Saves approved enquiries to data/enquiries.csv
# ==============================================================================

import csv
import json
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

try:
    import chromadb
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False


# ==============================================================================
# 1. ENVIRONMENT SETUP (VS CODE .env + GOOGLE COLAB SECRETS)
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
        raise ValueError("Groq API key not found. Set GROQ_API_KEY or agent1 in .env or Colab Secrets.")
    os.environ["GROQ_API_KEY"] = key
    return key


load_api_key()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)


# ==============================================================================
# 2. SHOWROOM CATALOGUE, RAG KNOWLEDGE BASE & CSV STORAGE
# ==============================================================================

CARS = {
    "tata nexon": {
        "price": "₹8–15 lakh",
        "fuel": ["Petrol", "Diesel", "Electric"],
        "type": "SUV"
    },
    "hyundai creta": {
        "price": "₹11–20 lakh",
        "fuel": ["Petrol", "Diesel"],
        "type": "SUV"
    },
    "maruti suzuki swift": {
        "price": "₹6–9 lakh",
        "fuel": ["Petrol"],
        "type": "Hatchback"
    },
    "mahindra thar": {
        "price": "₹11–18 lakh",
        "fuel": ["Petrol", "Diesel"],
        "type": "SUV"
    }
}

SHOWROOM_FAQS = {
    "test_drive": "Customers can request a test drive by contacting the showroom and providing their preferred date and time.",
    "booking": "Customers can reserve a vehicle by contacting the showroom sales team.",
    "booking_amount": "The booking amount depends on the selected vehicle and current showroom policy. Confirm the exact amount with the sales team.",
    "finance": "Vehicle finance options are available subject to lender approval and customer eligibility.",
    "emi": "EMI depends on the vehicle price, down payment, interest rate and loan tenure.",
    "exchange": "Customers can enquire about exchanging their existing vehicle. The exchange value depends on vehicle inspection.",
    "insurance": "Vehicle insurance options can be discussed with the showroom sales team.",
    "registration": "Vehicle registration charges depend on the applicable location and vehicle category.",
    "warranty": "Warranty coverage depends on the vehicle manufacturer and model. Refer to the official warranty terms.",
    "service": "Vehicle servicing should follow the manufacturer's recommended service schedule.",
    "delivery": "Vehicle delivery dates depend on vehicle availability and completion of the required documentation.",
    "discounts": "Available discounts and offers must be confirmed with the showroom sales team.",
    "availability": "Vehicle availability can change. Customers should confirm current stock with the showroom.",
    "colours": "Available colours depend on the model, variant and current stock.",
    "documents": "Customers may need identity proof, address proof and other documents required by the lender or registration authority.",
    "cancellation": "Booking cancellation and refund conditions depend on the showroom's booking terms. Confirm them before booking."
}

faq_collection = None
if HAS_CHROMADB:
    try:
        chroma_client = chromadb.Client()
        faq_collection = chroma_client.get_or_create_collection(name="car_showroom_faq")
        faq_collection.upsert(ids=list(SHOWROOM_FAQS.keys()), documents=list(SHOWROOM_FAQS.values()))
    except Exception:
        faq_collection = None


def save_enquiry(enquiry: dict, path: str = "data/enquiries.csv") -> None:
    """Append one manager-approved showroom enquiry to the local CSV ledger."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    is_new = not os.path.exists(path)
    fields = ["name", "car", "budget", "fuel_preference", "purchase_timeline", "price_range"]
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow({k: enquiry.get(k) for k in fields})


# ==============================================================================
# 3. TOOLS & FAQ SPECIALIST AGENT (FROM DAYS 5 & 6)
# ==============================================================================

@tool
def get_car_details(car_name: str) -> str:
    """Get specifications, price range, fuel types, and body type of a showroom car."""
    car = CARS.get(car_name.lower().strip())
    if car is None:
        return f"{car_name} is not in our catalogue. Available cars: {', '.join(CARS.keys())}"
    return json.dumps(car, ensure_ascii=False)


@tool
def get_car_price(car_name: str) -> str:
    """Get the listed showroom price range of a car."""
    car = CARS.get(car_name.lower().strip())
    if car is None:
        return f"{car_name} is not available in our showroom catalogue."
    return f"Listed price range: {car['price']}"


@tool
def is_showroom_open() -> str:
    """Check car showroom opening hours."""
    return "Showroom hours: Monday to Saturday 9:30 am to 8:00 pm, Sunday 10:00 am to 6:00 pm."


@tool
def search_showroom_faq(question: str) -> str:
    """Search showroom policies about test drives, booking, finance, EMI, exchange,
    insurance, registration, warranty, service, delivery, discounts, colours, and documents.
    """
    if faq_collection is not None:
        results = faq_collection.query(query_texts=[question], n_results=3)
        docs = results.get("documents", [[]])[0]
        if docs:
            return "\n".join(docs)

    q_words = set(question.lower().split())
    scored = []
    for k, text in SHOWROOM_FAQS.items():
        score = sum(1 for w in q_words if w in text.lower() or w in k.lower())
        if score > 0:
            scored.append((score, text))
    scored.sort(key=lambda x: x[0], reverse=True)
    return "\n".join(text for _, text in scored[:3]) if scored else "No matching showroom information found."


FAQ_PROMPT = """
You are the FAQ & Specs assistant for our AI Car Showroom.
MANDATORY: Always call get_car_details for specs, get_car_price for prices,
is_showroom_open for timings, and search_showroom_faq for policies.
Never invent or guess prices or policies from memory.
If the answer isn't found, say: "I don't have that information. Please check with the showroom team."
Keep answers concise (under 55 words), in English or Telugu matching the customer.
"""

faq_agent = create_agent(
    model=llm,
    tools=[search_showroom_faq, get_car_details, get_car_price, is_showroom_open],
    system_prompt=FAQ_PROMPT
)


# ==============================================================================
# 4. HAND-OFF MODELS & SHARED GRAPH STATE
# ==============================================================================

class Intent(BaseModel):
    category: Literal["enquiry", "faq", "other"] = Field(
        description=(
            "faq: customer asks about car specs, prices, timings, test drive policy, or showroom policies; "
            "enquiry: customer wants to submit a purchase enquiry or buy a specific car; "
            "other: greetings or unrelated messages"
        )
    )


class CarEnquiry(BaseModel):
    """Validated customer enquiry baton passed from Sales & Support to Manager & Operations."""
    name: str = Field(description="Customer's first name")
    car: Literal["tata nexon", "hyundai creta", "maruti suzuki swift", "mahindra thar"] = Field(
        description="Selected car from the showroom catalogue"
    )
    budget: str = Field(description="Customer's stated budget")
    fuel_preference: Literal["Petrol", "Diesel", "Electric", "Not sure"] = Field(
        description="Customer's preferred fuel type"
    )
    purchase_timeline: str = Field(description="When the customer plans to buy")


class ShowroomState(TypedDict, total=False):
    message: str
    intent: str
    enquiry: dict | None
    approved: bool
    reply: str


classifier = llm.with_structured_output(Intent)
extractor = llm.with_structured_output(CarEnquiry)


# ==============================================================================
# 5. WORKFLOW NODES & APPROVAL GRAPH (SALES -> MANAGER APPROVAL -> OPERATIONS)
# ==============================================================================

def classify(state: ShowroomState) -> dict:
    try:
        result = classifier.invoke([
            (
                "system",
                "Classify the showroom message into faq, enquiry, or other. "
                "Questions asking about policies, test drives, prices, specs, or timings are ALWAYS 'faq'. "
                "Only choose 'enquiry' when the customer is giving purchase enquiry details or ordering a car."
            ),
            ("human", state["message"])
        ])
        return {"intent": result.category}
    except Exception:
        low = state["message"].lower()
        if any(w in low for w in ("price", "test drive", "policy", "open", "hours", "exchange", "warranty")):
            return {"intent": "faq"}
        if any(w in low for w in ("nexon", "creta", "swift", "thar", "budget", "buy", "book", "bmw")):
            return {"intent": "enquiry"}
        return {"intent": "other"}


def answer_faq(state: ShowroomState) -> dict:
    result = faq_agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    return {"reply": result["messages"][-1].content}


def other(state: ShowroomState) -> dict:
    return {
        "reply": (
            "Welcome to our AI Car Showroom! I can help with Tata Nexon, Hyundai Creta, "
            "Maruti Suzuki Swift, and Mahindra Thar specs, prices, policies, or purchase enquiries."
        )
    }


def sales(state: ShowroomState) -> dict:
    """Sales & Support: validate CarEnquiry schema + fuel availability before manager hand-off."""
    try:
        enq = extractor.invoke([
            (
                "system",
                "Extract complete car showroom enquiry details. Allowed cars: "
                "tata nexon, hyundai creta, maruti suzuki swift, mahindra thar."
            ),
            ("human", state["message"])
        ])
        available_fuels = CARS[enq.car]["fuel"]
        if enq.fuel_preference != "Not sure" and enq.fuel_preference not in available_fuels:
            return {
                "enquiry": None,
                "reply": (
                    f"{enq.fuel_preference} is not offered for {enq.car.title()}. "
                    f"Available fuel options: {', '.join(available_fuels)}."
                )
            }
        enquiry_dict = {**enq.model_dump(), "price_range": CARS[enq.car]["price"]}
        return {"enquiry": enquiry_dict}
    except Exception:
        return {
            "enquiry": None,
            "reply": (
                "Sorry, I couldn't read a valid enquiry. Please share your name, a car from our "
                "catalogue (Tata Nexon, Hyundai Creta, Maruti Suzuki Swift, or Mahindra Thar), "
                "budget, fuel preference, and purchase timeline."
            )
        }


def manager_approval(state: ShowroomState) -> dict:
    """Human-in-the-loop gate: pauses before Operations saves any enquiry."""
    decision = interrupt({"question": "Approve this showroom enquiry?", "enquiry": state["enquiry"]})
    return {"approved": str(decision).strip().lower() in ("yes", "y")}


def operations(state: ShowroomState) -> dict:
    """Operations: saves approved enquiry to CSV and sends confirmation."""
    e = state["enquiry"]
    save_enquiry(e)
    return {
        "reply": (
            f"Enquiry approved & saved for {e['name']}! "
            f"Car: {e['car'].title()} ({e['price_range']}, {e['fuel_preference']}), "
            f"Budget: {e['budget']}, Timeline: {e['purchase_timeline']}."
        )
    }


def decline(state: ShowroomState) -> dict:
    """Polite rejection when the showroom manager declines."""
    return {
        "reply": (
            "Sorry, we cannot confirm this showroom enquiry right now. "
            "Our showroom team will reach out to you shortly."
        )
    }


def route_intent(state: ShowroomState) -> str:
    return state["intent"]


def after_sales(state: ShowroomState) -> str:
    return "manager_approval" if state.get("enquiry") else END


def after_approval(state: ShowroomState) -> str:
    return "operations" if state.get("approved") else "decline"


builder = StateGraph(ShowroomState)
builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("other", other)
builder.add_node("sales", sales)
builder.add_node("manager_approval", manager_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_intent, {"faq": "faq", "enquiry": "sales", "other": "other"})
builder.add_edge("faq", END)
builder.add_edge("other", END)
builder.add_conditional_edges("sales", after_sales, {"manager_approval": "manager_approval", END: END})
builder.add_conditional_edges("manager_approval", after_approval, {"operations": "operations", "decline": "decline"})
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())


# ==============================================================================
# 6. EXECUTION HARNESS, AUTOMATED VERIFICATION & INTERACTIVE TERMINAL
# ==============================================================================

def run_turn(msg: str, manager_decision: str | None = None) -> dict:
    """Run one showroom message through the graph, handling manager interrupt/resume."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"message": msg}, config)

    if "__interrupt__" in result:
        e = result["__interrupt__"][0].value["enquiry"]
        print(
            f"MANAGER, approve? {e['name']} · {e['car'].title()} ({e['fuel_preference']}) · "
            f"Budget: {e['budget']} · Timeline: {e['purchase_timeline']} · {e['price_range']}"
        )
        answer = manager_decision if manager_decision is not None else input("yes / no: ")
        if manager_decision is not None:
            print(f"yes / no: {answer}")
        result = graph.invoke(Command(resume=answer), config)

    return result


def run_demo_tests() -> None:
    """Verify FAQ, Greeting, Approved Enquiry, Declined Enquiry, and Invalid Car paths."""
    print("=" * 65)
    print("DAY 7 CAR SHOWROOM APPROVAL WORKFLOW VERIFICATION")
    print("=" * 65)

    demos = [
        ("FAQ Query", "Can I request a test drive? Also what is the price of Hyundai Creta?", None),
        ("Greeting", "Good morning!", None),
        ("Valid Enquiry (Approved)", "I'm Ravi, want Tata Nexon Petrol, budget 12 lakhs, buying next month", "yes"),
        ("Valid Enquiry (Declined)", "Hi I'm Sravani, interested in Mahindra Thar Diesel, budget 16 lakhs, January", "no"),
        ("Unsupported Car", "I'm Kiran, want a BMW X5 Electric around 50 lakhs next week", None),
    ]

    for label, message, decision in demos:
        print(f"\n[{label}] Customer: {message}")
        res = run_turn(message, manager_decision=decision)
        print("Bot:", res.get("reply"))


def run_interactive_cli() -> None:
    """Interactive terminal chat for VS Code or Colab."""
    print("\n" + "=" * 65)
    print("INTERACTIVE MODE (Type 'quit' to stop)")
    print("=" * 65)

    while True:
        try:
            msg = input("\nCustomer (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive mode.")
            break
        if not msg or msg.lower() == "quit":
            break
        try:
            res = run_turn(msg)
            print("Bot:", res.get("reply"))
        except Exception as e:
            print("Bot: Sorry, I couldn't process that message. (", e, ")")


if __name__ == "__main__":
    print("Car Showroom Day 7 Approval Workflow compiled successfully!")
    run_demo_tests()
    run_interactive_cli()
