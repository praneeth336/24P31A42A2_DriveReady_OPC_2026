# Day 6 · Workflows, Planning, and LangGraph (Car Showroom Router)

## Overview
Day 6 moves the **AI Car Showroom Assistant** from **Level 2 (Single Agent)** to **Level 3 (Multi-Agent Workflows)** using **LangGraph**:
1. **Intent Classification**: Routes each customer message into `enquiry`, `faq`, or `other`.
2. **Specialist Agents**: Separates **FAQ & Specs** (`faq_agent`) from **Purchase Enquiries** (`enquiry_agent`), giving each agent only the tools it needs.
3. **Observability**: Renders the graph structure (`draw_mermaid`) and streams step-by-step updates (`graph.stream`).

Built directly on **Days 1–5**, reusing the showroom `CARS` catalogue, `CarEnquiry` schema, and 16 `SHOWROOM_FAQS` policies.

---

## Core Concepts & Simple Analogies

### 1. Workflows vs. Agents
- **Workflow (The Train)**: Follows fixed tracks you define in code (`START -> classify -> route -> handler -> END`).
- **Agent (The Auto-Rickshaw)**: Chooses its own route and tool calls dynamically at runtime.
- **Best Practice**: **Workflow on the outside, focused agents on the inside.**

### 2. Planning Techniques
- **Chain-of-Thought (CoT)**: Reasons step by step in one reply (*showing steps in a math exam*).
- **ReAct**: `Think -> Tool -> Observe -> Repeat` (*tasting food while cooking*).
- **Plan-and-Execute**: Writes a numbered plan first, then executes step by step (*wedding planner checklist*).

### 3. The Router (Hospital Reception Desk)
Before LangGraph, routing is structured classification + `if/else`:
- A hospital receptionist listens to a patient and directs them to the right department—without treating them directly.
- LangGraph turns that logic into a visual, inspectable graph.

### 4. Shared State (`ShowroomState`)
Every node reads from and writes to one shared `TypedDict`:
```python
class ShowroomState(TypedDict):
    message: str   # Customer query
    intent: str    # Set by classify node ("enquiry", "faq", "other")
    reply: str     # Set by specialist node
```
> **Analogy**: A **car service job card**—each department writes only its own section without rewriting the whole card.

### 5. Nodes, Edges & Conditional Routing
- **Nodes**: Python functions (`classify`, `answer_faq`, `handle_enquiry`, `other`).
- **Conditional Edges (Traffic Police at a Junction)**: `route(state)` inspects `state["intent"]` and directs flow to `"enquiry"`, `"faq"`, or `"other"`.

### 6. Observability: `invoke()` vs. `stream()`
- `graph.invoke(...)`: Final output only (*the final match score*).
- `graph.stream(..., stream_mode="updates")`: One update per node (*ball-by-ball replay*), making routing mistakes easy to debug.

### 7. Specialist Agents Inside the Graph
- **`faq_agent`**: Uses `[search_showroom_faq, get_car_details, get_car_price, is_showroom_open]`. Cannot call `log_enquiry`, so it can never accidentally save a lead.
- **`enquiry_agent`**: Uses `[get_car_details, get_car_price, log_enquiry]` to collect all 5 fields (`name`, `car`, `budget`, `fuel_preference`, `purchase_timeline`) and validate fuel compatibility.

---

## Day 6 Summary in One Table

| Concept | What It Does | Real-World Analogy |
| :--- | :--- | :--- |
| **Workflow vs Agent** | Fixed outer path vs dynamic tool choices | Train vs auto-rickshaw |
| **Planning** | CoT, ReAct, Plan-and-Execute | Show work, taste while cooking, checklist |
| **Router** | Classify intent once, then branch | Hospital reception desk |
| **State (`TypedDict`)** | Shared dict updated incrementally | Car service job card |
| **Nodes & Edges** | Steps and connecting arrows (`START` to `END`) | Stations and tracks on a metro map |
| **Conditional Edges** | Branches execution by state value | Traffic police at a junction |
| **Streaming** | Live step-by-step graph updates | Ball-by-ball cricket replay |
| **Specialist Agents** | Scoped tools and short focused prompts | Showroom departments (Specs Desk vs Sales Desk) |

---

## How to Run (`task6.py`)
Supports both **VS Code** (`.env`) and **Google Colab** (`userdata.get("agent1")`):
```bash
pip install -U langchain langchain-groq langgraph langchain-core chromadb python-dotenv pydantic
cd day6
python task6.py
```
