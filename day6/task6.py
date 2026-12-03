# ==============================================================================
# DAY 6: WORKFLOWS, PLANNING AND LANGGRAPH (CAR SHOWROOM ROUTER)
#
# Install required packages in VS Code (.venv) or Colab before running:
#   pip install -U langchain langchain-groq langgraph langchain-core chromadb python-dotenv pydantic
#
# Supports Days 1–5 (Car Showroom catalogue CARS, CarEnquiry validation, and
# 16 SHOWROOM_FAQS policies) using Day 6 LangGraph Router & Specialist Agents:
# 1. Shared State Definition: ShowroomState (TypedDict)
# 2. Structured Intent Classification: Intent ("enquiry", "faq", "other")
# 3. Dedicated Specialist Agents:
#    - faq_agent: answers vehicle specs, prices, hours, and showroom policies
#    - enquiry_agent: collects & validates customer car enquiries
# 4. LangGraph Workflow: START -> classify -> route -> {enquiry, faq, other} -> END
# 5. Stream Execution & Alternative Text Classifier comparison
# ==============================================================================

import json
import os
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langchain.agents import create_agent

try:
    import chromadb
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False


# ==============================================================================
# 1. SETUP & MODEL INITIALIZATION (VS CODE .env + GOOGLE COLAB SECRETS)
# ==============================================================================

def load_api_key() -> str:
    """Load Groq API key from .env (VS Code) or Colab Secrets."""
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
# 2. CAR SHOWROOM DATA & RAG KNOWLEDGE BASE (FROM DAYS 2–5)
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


class CarEnquiry(BaseModel):
    """Pydantic enquiry validation schema (from Day 4)."""
    name: str = Field(description="Customer's name")
    car: Literal["tata nexon", "hyundai creta", "maruti suzuki swift", "mahindra thar"] = Field(
        description="Selected car from the showroom catalogue"
    )
    budget: str = Field(description="Customer's preferred budget")
    fuel_preference: Literal["Petrol", "Diesel", "Electric", "Not sure"] = Field(
        description="Customer's preferred fuel type"
    )
    purchase_timeline: str = Field(description="When the customer plans to purchase the car")


# ==============================================================================
# 3. STATE DEFINITION & STRUCTURED INTENT CLASSIFIER
# ==============================================================================

class ShowroomState(TypedDict):
    message: str   # Incoming customer message
    intent: str    # Set by classify node ("enquiry", "faq", or "other")
    reply: str     # Set by downstream specialist node


class Intent(BaseModel):
    category: Literal["enquiry", "faq", "other"] = Field(
        description=(
            "faq: customer asks about car specs, prices, showroom timings, test drive policy, or general policies; "
            "enquiry: customer explicitly gives details or asks to log/submit a purchase enquiry for a car; "
            "other: greetings or unrelated messages"
        )
    )


classifier = llm.with_structured_output(Intent)
print("Showroom state and structured classifier initialized!")


# ==============================================================================
# 4. SPECIALIST TOOLS & AGENTS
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
    return "\n".join(text for _, text in scored[:3]) if scored else "No matching showroom policy found."


@tool
def log_enquiry(
    name: str,
    car: str,
    budget: str,
    fuel_preference: str,
    purchase_timeline: str
) -> str:
    """Validate and record a confirmed customer car enquiry."""
    try:
        enquiry = CarEnquiry(
            name=name,
            car=car.lower().strip(),
            budget=budget,
            fuel_preference=fuel_preference,
            purchase_timeline=purchase_timeline
        )
    except Exception as e:
        return f"Could not log enquiry: {e}"

    available_fuels = CARS[enquiry.car]["fuel"]
    if enquiry.fuel_preference != "Not sure" and enquiry.fuel_preference not in available_fuels:
        return (
            f"{enquiry.fuel_preference} is not available for {enquiry.car}. "
            f"Available fuels: {', '.join(available_fuels)}."
        )

    return (
        f"Enquiry validated and logged for {enquiry.name}: "
        f"{enquiry.car.title()} ({enquiry.fuel_preference}), budget {enquiry.budget}, timeline {enquiry.purchase_timeline}."
    )


FAQ_PROMPT = """
You are the FAQ & Specs Assistant for our AI Car Showroom.
MANDATORY: Always call get_car_details for specs/fuel/type, get_car_price for prices,
is_showroom_open for timings, and search_showroom_faq for showroom policies.
Never invent or guess prices, specs, mileage, or policies from memory.
If unavailable, say: "I don't have that information. Please check with the showroom team."
Keep answers concise (under 60 words), in English or Telugu matching the customer.
"""

ENQUIRY_PROMPT = """
You are the Enquiry Assistant for our AI Car Showroom.
Use get_car_details and get_car_price to verify car options and prices.
Before calling log_enquiry, ensure you have:
1. Customer name
2. Car model (Tata Nexon, Hyundai Creta, Maruti Suzuki Swift, or Mahindra Thar)
3. Budget
4. Fuel preference (Petrol, Diesel, Electric, or Not sure)
5. Purchase timeline
Ask politely for anything missing; never save incomplete enquiries.
Never claim a test drive or booking is finalized—only that the enquiry is saved.
"""

faq_agent = create_agent(
    model=llm,
    tools=[search_showroom_faq, get_car_details, get_car_price, is_showroom_open],
    system_prompt=FAQ_PROMPT
)

enquiry_agent = create_agent(
    model=llm,
    tools=[get_car_details, get_car_price, log_enquiry],
    system_prompt=ENQUIRY_PROMPT
)

print("Specialist showroom agents (faq_agent & enquiry_agent) created!")


# ==============================================================================
# 5. LANGGRAPH NODES, ROUTING & COMPILATION
# ==============================================================================

def classify(state: ShowroomState) -> dict:
    """Classifier node: updates only 'intent' in state."""
    try:
        result = classifier.invoke([
            (
                "system",
                "Classify the customer message into faq, enquiry, or other. "
                "Questions about policies, test drives, hours, or car prices are ALWAYS 'faq'. "
                "Only choose 'enquiry' when the customer wants to submit/log a purchase enquiry."
            ),
            ("human", state["message"])
        ])
        return {"intent": result.category}
    except Exception:
        return {"intent": classify_message(state["message"])}


def ask_agent(agent, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return result["messages"][-1].content


def answer_faq(state: ShowroomState) -> dict:
    """FAQ specialist node."""
    return {"reply": ask_agent(faq_agent, state["message"])}


def handle_enquiry(state: ShowroomState) -> dict:
    """Enquiry specialist node."""
    return {"reply": ask_agent(enquiry_agent, state["message"])}


def other(state: ShowroomState) -> dict:
    """Polite greeting / redirect node."""
    return {
        "reply": (
            "Welcome to our AI Car Showroom! I can help you explore Tata Nexon, "
            "Hyundai Creta, Maruti Suzuki Swift, and Mahindra Thar, check prices, "
            "answer policies, or log a purchase enquiry."
        )
    }


def route(state: ShowroomState) -> str:
    return state["intent"]


builder = StateGraph(ShowroomState)
builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("enquiry", handle_enquiry)
builder.add_node("other", other)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {"enquiry": "enquiry", "faq": "faq", "other": "other"}
)
builder.add_edge("faq", END)
builder.add_edge("enquiry", END)
builder.add_edge("other", END)

graph = builder.compile()
print("LangGraph Car Showroom router compiled!")

try:
    from IPython.display import Image, display
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
    print("\nMermaid Graph Definition:")
    print(graph.get_graph().draw_mermaid())


# ==============================================================================
# 6. STREAMING VERIFICATION DEMO & ALTERNATIVE TEXT CLASSIFIER
# ==============================================================================

test_messages = [
    "What are your showroom opening hours and test drive policy?",
    "Hi, I'm Ravi. Log an enquiry for Tata Nexon, budget 12 lakhs, Petrol, buying next month.",
    "Hello, good morning!"
]

stream_log = []

for msg in test_messages:
    print("\n" + "=" * 55)
    print("CUSTOMER:", msg)
    print("=" * 55)
    for step in graph.stream({"message": msg}, stream_mode="updates"):
        print("GRAPH UPDATE:", step)
        stream_log.append({"customer_message": msg, "graph_update": step})

print(f"\nAll Day 6 showroom router tests completed! Total step updates: {len(stream_log)}")


def classify_message(message: str) -> str:
    """Alternative prompt-based text classifier for comparison."""
    response = llm.invoke([
        {
            "role": "system",
            "content": (
                "Classify the car showroom customer message into exactly ONE word: "
                "enquiry (wants to submit an enquiry or buy a car), "
                "faq (asks about car specs, prices, timings or policies), "
                "or other (greetings or unrelated). Return ONLY one word."
            )
        },
        {"role": "user", "content": message}
    ])
    intent = response.content.strip().lower()
    if "enquiry" in intent:
        return "enquiry"
    if "faq" in intent:
        return "faq"
    return "other"


print("\nText-based classifier check:")
for msg in test_messages:
    print(f"'{msg}' -> {classify_message(msg)}")
