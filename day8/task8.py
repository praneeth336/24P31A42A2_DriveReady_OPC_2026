# ==============================================================================
# DAY 8: AN AI WORKFORCE WITH A SUPERVISOR (CAR SHOWROOM EDITION)
#
# Install required packages in VS Code (.venv) or Colab before running:
#   pip install -U langchain langchain-groq langgraph langchain-core chromadb python-dotenv pydantic
#
# Unifies Days 1–7 into a Supervised Multi-Agent Car Showroom Workforce:
# - Day 1–5: CARS catalogue, CarEnquiry validation, 16 SHOWROOM_FAQS policies (RAG)
# - Day 6: Specialist Agents & LangGraph routing
# - Day 7: VS Code .env + Colab Secrets, State hand-off, InMemorySaver & interrupt/resume
# - Day 8: 3 Specialist Roles (Marketing, Sales & Support, Operations) managed by
#          a Hub-and-Spoke Supervisor (code rules first, structured LLM second),
#          recursion_limit fuse (GraphRecursionError), Showroom Quotation Slip, & team.log.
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
        raise ValueError("Groq API key not found in .env or Colab Secrets (agent1 / GROQ_API_KEY).")
    os.environ["GROQ_API_KEY"] = key
    return key


load_api_key()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)


# ==============================================================================
# 2. TOOLS LAYER (CARS CATALOGUE, SHOWROOM HOURS, RAG FAQS & CSV LEDGER)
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

HOURS = {
    "Mon-Sat": "9:30 am to 8:00 pm",
    "Sunday": "10:00 am to 6:00 pm",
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
        os.makedirs("data/chroma", exist_ok=True)
        chroma_client = chromadb.PersistentClient(path="data/chroma")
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
    """Get car showroom opening hours."""
    return f"Showroom hours: Mon-Sat {HOURS['Mon-Sat']}, Sunday {HOURS['Sunday']}."


@tool
def search_showroom_faq(question: str) -> str:
    """Search showroom policies: test drive, booking, finance, EMI, exchange,
    insurance, registration, warranty, service, delivery, discounts, colours, documents.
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


# ==============================================================================
# 3. ROLE CARDS & AGENT NODES (MARKETING, SALES & SUPPORT, MANAGER, OPERATIONS)
# ==============================================================================

class CarEnquiry(BaseModel):
    """Validated showroom enquiry baton written by Sales & Support."""
    name: str = Field(description="Customer's first name")
    car: Literal["tata nexon", "hyundai creta", "maruti suzuki swift", "mahindra thar"] = Field(
        description="Selected car from the showroom catalogue"
    )
    budget: str = Field(description="Customer's stated budget")
    fuel_preference: Literal["Petrol", "Diesel", "Electric", "Not sure"] = Field(
        description="Customer's preferred fuel type"
    )
    purchase_timeline: str = Field(description="When the customer plans to buy")


class EnquiryCheck(BaseModel):
    """Completeness guard: only emit CarEnquiry when all 5 required fields are valid."""
    complete: bool = Field(
        description=(
            "True ONLY if customer name, a valid catalogue car (tata nexon, hyundai creta, "
            "maruti suzuki swift, or mahindra thar), budget, fuel preference, and purchase timeline are ALL provided"
        )
    )
    enquiry: Optional[CarEnquiry] = Field(
        default=None,
        description="Fill only when complete is true"
    )


SALES_PROMPT = """
You are Sales & Support for our AI Car Showroom.
Available cars: Tata Nexon, Hyundai Creta, Maruti Suzuki Swift, Mahindra Thar.
MANDATORY TOOL USE:
- Always call get_car_price or get_car_details before stating ANY car price or specification.
- Always call search_showroom_faq before answering ANY showroom policy question (exchange, finance, test drive, warranty, etc.).
- Always call is_showroom_open for timings.
NEVER invent or recall prices or policies from memory.
If a customer wants to submit an enquiry, check that they provide:
name, car model, budget, fuel preference, and purchase timeline; ask politely for anything missing or unsupported.
When complete and valid, quote the tool's listed price range and mention the showroom manager will review it.
Keep replies under 60 words, in English or Telugu matching the customer.
"""

sales_agent = create_agent(
    model=llm,
    tools=[get_car_details, get_car_price, is_showroom_open, search_showroom_faq],
    system_prompt=SALES_PROMPT
)
checker = llm.with_structured_output(EnquiryCheck)


def sales(state: dict) -> dict:
    """Sales & Support: answers questions and prepares checked enquiries (only writer of 'enquiry')."""
    result = sales_agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    update = {
        "reply": result["messages"][-1].content,
        "done": state.get("done", []) + ["sales"]
    }

    try:
        check = checker.invoke([
            (
                "system",
                "Check if the message gives a complete valid showroom enquiry (name, valid car "
                "from tata nexon/hyundai creta/maruti suzuki swift/mahindra thar, budget, fuel_preference, "
                "and purchase_timeline). If not complete or car is unsupported, set complete=False and enquiry=None."
            ),
            ("human", state["message"])
        ])
        if check.complete and check.enquiry:
            e = check.enquiry.model_dump()
            available_fuels = CARS[e["car"]]["fuel"]
            if e["fuel_preference"] == "Not sure" or e["fuel_preference"] in available_fuels:
                e["price_range"] = CARS[e["car"]]["price"]
                update["enquiry"] = e
            else:
                update["reply"] = (
                    f"{e['fuel_preference']} is not listed for {e['car'].title()}. "
                    f"Available fuel options: {', '.join(available_fuels)}."
                )
    except Exception:
        pass

    log.info("sales: enquiry=%s", update.get("enquiry"))
    return update


def marketing(state: dict) -> dict:
    """Marketing: drafts promotional showroom posts for manager review (only writer of 'post')."""
    post = llm.invoke([
        (
            "system",
            "You write short, engaging social media posts for an Indian Car Showroom "
            "(featuring Tata Nexon, Hyundai Creta, Maruti Suzuki Swift, or Mahindra Thar). "
            "Under 45 words. Never invent prices or discounts not provided by the manager."
        ),
        ("human", state["message"])
    ]).content

    log.info("marketing: draft post written")
    return {
        "post": post,
        "reply": "Draft post for manager review:\n" + post,
        "done": state.get("done", []) + ["marketing"]
    }


def manager_approval(state: dict) -> dict:
    """Human-in-the-loop gate: pauses before Operations saves/quotes (only writer of 'approved')."""
    decision = interrupt({"question": "Approve this showroom enquiry?", "enquiry": state["enquiry"]})
    approved = str(decision).strip().lower() in ("yes", "y")
    log.info("manager_approval: approved=%s", approved)
    return {"approved": approved}


def operations(state: dict) -> dict:
    """Operations: saves approved enquiry to CSV and issues Quotation Slip (only writer of 'quotation')."""
    e = state["enquiry"]
    save_enquiry(e)
    quotation = (
        f"SHOWROOM ENQUIRY SLIP · AI Car Showroom\n"
        f"Customer: {e['name']} | Car: {e['car'].title()} ({e['fuel_preference']})\n"
        f"Listed Price: {e['price_range']} | Budget: {e['budget']} | Timeline: {e['purchase_timeline']}"
    )
    log.info("operations: saved and issued quotation slip for %s", e["car"])
    return {
        "quotation": quotation,
        "reply": f"Confirmed, {e['name']}!\n{quotation}",
        "done": state.get("done", []) + ["operations"]
    }


def decline(state: dict) -> dict:
    """Decline step when the showroom manager says no."""
    log.info("decline: manager said no")
    return {
        "reply": "Sorry, we cannot confirm this showroom enquiry right now. Our team will reach out shortly.",
        "done": state.get("done", []) + ["decline"]
    }


# ==============================================================================
# 4. SHARED-STATE CONTRACT, SUPERVISOR & HUB-AND-SPOKE WORKFLOW GRAPH
# ==============================================================================

class ShowroomTeamState(TypedDict, total=False):
    message: str      # written by: app              read by: supervisor, sales, marketing
    reply: str        # written by: active node      read by: app
    enquiry: dict     # written by: sales ONLY       read by: manager_approval, operations
    approved: bool    # written by: manager ONLY     read by: supervisor, after_approval
    quotation: str    # written by: operations ONLY  read by: app
    post: str         # written by: marketing ONLY   read by: app / manager
    done: list        # updated by: each worker      read by: supervisor
    next: str         # written by: supervisor ONLY  read by: route edge


class Decision(BaseModel):
    """Supervisor routing decision with logged reason."""
    next: Literal["marketing", "sales", "operations", "FINISH"]
    reason: str = Field(description="One short reason for choosing this worker or FINISH")


SUPERVISOR_PROMPT = """
You manage the AI Car Showroom team. Choose who works next.
- marketing: the MANAGER asks for a promotional post or campaign text (messages starting "Manager:" or "Owner:").
- sales: a CUSTOMER asks about cars, specs, prices, policies, or wants to submit an enquiry.
- operations: a complete showroom enquiry exists (has_enquiry is true) and hasn't been processed.
- FINISH: the request has been fully handled.
Each worker acts at most once per request.
"""

decider = llm.with_structured_output(Decision)


def supervisor(state: ShowroomTeamState) -> dict:
    """Hub coordinator: hard code rules first (instant, free), structured LLM second."""
    done = state.get("done", [])

    if "approved" in state:
        nxt, why = "FINISH", "enquiry handled"
    elif "marketing" in done:
        nxt, why = "FINISH", "post drafted"
    elif "sales" in done and not state.get("enquiry"):
        nxt, why = "FINISH", "customer answered"
    elif state.get("enquiry") and "operations" not in done and "decline" not in done:
        nxt, why = "operations", "complete enquiry ready for manager approval and operations"
    else:
        summary = {
            "message": state["message"],
            "done": done,
            "has_enquiry": "enquiry" in state
        }
        d = decider.invoke([
            ("system", SUPERVISOR_PROMPT),
            ("human", json.dumps(summary))
        ])
        nxt, why = d.next, d.reason

    log.info("supervisor -> %s (%s)", nxt, why)
    return {"next": nxt}


def route(state: ShowroomTeamState) -> str:
    return state["next"]


def after_approval(state: ShowroomTeamState) -> str:
    return "operations" if state["approved"] else "decline"


builder = StateGraph(ShowroomTeamState)

for node_name, node_fn in [
    ("supervisor", supervisor),
    ("sales", sales),
    ("marketing", marketing),
    ("manager_approval", manager_approval),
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
        "operations": "manager_approval",   # operations ALWAYS routes through manager_approval first
        "FINISH": END
    }
)

builder.add_conditional_edges(
    "manager_approval",
    after_approval,
    {
        "operations": "operations",
        "decline": "decline"
    }
)

for worker in ["sales", "marketing", "operations", "decline"]:
    builder.add_edge(worker, "supervisor")

graph = builder.compile(checkpointer=InMemorySaver())


# ==============================================================================
# 5. EXECUTION HARNESS, AUTOMATED SIGN-OFF TESTS & INTERACTIVE TERMINAL
# ==============================================================================

def run_turn(msg: str, manager_decision: str | None = None) -> dict:
    """Invoke the showroom supervisor graph with recursion_limit=15 and interrupt handling."""
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "recursion_limit": 15
    }
    try:
        result = graph.invoke({"message": msg, "done": []}, config)
        if "__interrupt__" in result:
            e = result["__interrupt__"][0].value["enquiry"]
            print(
                f"MANAGER, approve? {e['name']} · {e['car'].title()} ({e['fuel_preference']}) · "
                f"Budget: {e['budget']} · Timeline: {e['purchase_timeline']} · {e['price_range']}"
            )
            ans = manager_decision if manager_decision is not None else input("yes / no: ")
            if manager_decision is not None:
                print(f"yes / no: {ans}")
            result = graph.invoke(Command(resume=ans), config)
        return result
    except GraphRecursionError:
        log.warning("GraphRecursionError triggered at recursion_limit=15")
        return {
            "reply": "Sorry, that took longer than expected. Our showroom team will reply personally."
        }


def run_signoff_tests() -> None:
    """Run all 5 Day 8 Car Showroom multi-agent sign-off scenarios end-to-end."""
    print("=" * 65)
    print("DAY 8 CAR SHOWROOM MULTI-AGENT SIGN-OFF VERIFICATION")
    print("=" * 65)

    scenarios = [
        ("1. Policy & Price FAQ", "Can I exchange my old car and what is the price of Hyundai Creta?", None),
        ("2. Complete Enquiry (Approved)", "I'm Ravi, want a Tata Nexon Petrol, budget 12 lakhs, buying next month", "yes"),
        ("3. Complete Enquiry (Declined)", "I'm Sravani, interested in Mahindra Thar Diesel, budget 16 lakhs, January", "no"),
        ("4. Manager Marketing Post", "Manager: write a Diwali campaign post for Tata Nexon EV", None),
        ("5. Unsupported Car", "I'm Kiran, want to book a BMW X5 for 50 lakhs next week", None),
    ]

    for label, message, decision in scenarios:
        print(f"\n[{label}] Input: {message}")
        res = run_turn(message, manager_decision=decision)
        print("Bot:", res.get("reply"))


def run_interactive_cli() -> None:
    """Interactive terminal loop for VS Code or Colab."""
    print("\n" + "=" * 65)
    print("Type a customer query, or start with 'Manager:' for marketing requests. 'quit' to stop.")
    print("=" * 65)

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
    print("Car Showroom Day 8 Supervisor Workforce ready!")
    run_signoff_tests()
    run_interactive_cli()
