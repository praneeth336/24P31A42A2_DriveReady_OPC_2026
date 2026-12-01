# Day 7 · VS Code, Hand-offs, and Owner Approval

## Overview
Day 7 moves the project out of Google Colab into a production-style **VS Code** environment and adds **human-in-the-loop owner approval** between agents.

Building directly on **Day 5 (RAG FAQ search)** and **Day 6 (LangGraph router + specialist agents)**, `task7.py` implements:
1. **VS Code & Colab Compatibility**: Loads secrets from `.env` using `python-dotenv` (with automatic fallback to Colab Secrets).
2. **State Hand-off (`Order` baton)**: **Sales & Support** extracts and validates a structured order with Pydantic before passing it to the owner and **Operations**.
3. **Checkpoints & `interrupt()` / `Command(resume=...)`**: The graph pauses safely at `owner_approval`, waits for the owner's `yes` or `no`, and resumes from that exact step without restarting earlier nodes.
4. **CSV Persistence**: Only owner-approved orders reach `operations` and get saved to `data/orders.csv`.

---

## Core Concepts (Simple & Clear)

### 1. From Colab to VS Code
| Feature | Google Colab (Days 1–6) | VS Code (Day 7+) |
| :--- | :--- | :--- |
| **Execution** | Cell-by-cell in browser | `python task7.py` in terminal |
| **API Keys** | Colab Secrets | `.env` file loaded via `load_dotenv()` |
| **Libraries** | `!pip install ...` per session | Virtual environment (`.venv`) + `requirements.txt` |
| **Saved Data** | Lost on runtime reset | Stored locally on disk (`data/orders.csv`) |

> **Analogy**: Colab is a **practice kitchen** in a cooking class. VS Code is **your own shop kitchen**—organized, persistent, and ready to stay open.

### 2. Project, `.venv`, and Secrets
- **`.venv`**: A private Python library box for this project alone so packages never conflict with other projects (*each student's own pencil box*).
- **`.env`**: Holds secret keys (`GROQ_API_KEY=...`), never shared publicly (*your locker key*).
- **`.gitignore`**: Always created before the first commit so `.env`, `.venv/`, and credentials are never pushed to GitHub.

### 3. When to Split One Agent into Two
Split an agent when you see warning signs:
- Too many tools causing wrong picks.
- Conflicting rules (*"chat warmly"* vs. *"be strict with database writes"*).
- A **human approval step** is required between talking and saving.

**Day 7 Split**:
- **Sales & Support**: Talks to customers, answers FAQs/prices, and validates a draft order.
- **Owner Approval**: Reviews the draft and decides `yes` or `no`.
- **Operations**: Saves only confirmed orders to `data/orders.csv`.

### 4. Hand-off Through State
Agents do not message each other directly. One writes a validated Pydantic `Order` into `BakeryState["order"]`, and the next reads it.
> **Analogy**: A **relay race baton**—passed cleanly from Sales to Owner to Operations.

### 5. Checkpoints (`InMemorySaver`)
Compiling the graph with `checkpointer=InMemorySaver()` saves state after every node under a `thread_id`.
> **Analogy**: **Saving a video game**. If the run pauses to wait for an owner decision, resuming with the same `thread_id` continues from the saved checkpoint rather than starting over.

### 6. Human-in-the-Loop (`interrupt()` & `Command(resume=...)`)
- **Rule of thumb**: Ask a human before actions involving **money**, **customer promises**, or **irreversible writes**.
- Inside `owner_approval`:
  ```python
  decision = interrupt({"question": "Approve this order?", "order": state["order"]})
  return {"approved": str(decision).strip().lower() in ("yes", "y")}
  ```
- When paused, the graph result contains `"__interrupt__"`. Your app collects `yes` / `no` and calls:
  ```python
  graph.invoke(Command(resume=answer), config)
  ```
- **Important**: Never put saving/sending code *before* `interrupt()` in the same node, because resuming restarts that node from its first line! Put saving in a separate `operations` node *after* approval.

---

## Workflow Architecture (`task7.py`)

```text
START ──▶ classify
           ├── "faq"   ──▶ faq_agent (search_faq, get_price, is_open) ──▶ END
           ├── "other" ──▶ polite greeting ──▶ END
           └── "order" ──▶ sales (Pydantic Order + total)
                             ├── invalid/missing ──▶ polite error ──▶ END
                             └── valid order ──▶ owner_approval [interrupt()]
                                                   ├── "yes" ──▶ operations (save to CSV) ──▶ END
                                                   └── "no"  ──▶ decline (nothing saved) ──▶ END
```

Notice how **no edge reaches `operations` except through `owner_approval`**. The rule *"nothing is saved without the owner's yes"* is enforced by the graph structure itself.

---

## Day 7 Summary in One Table

| Concept | One-Line Meaning | Real-World Analogy |
| :--- | :--- | :--- |
| **Colab → VS Code** | Real folder, terminal, `.env` | Practice kitchen → your own shop |
| **`.venv` & `.gitignore`** | Isolated libraries + secret protection | Pencil box + keeping locker key private |
| **Splitting Agents** | Separate tools, rules, and human gates | Hiring a second specialist |
| **State Hand-off** | Checked Pydantic dict passed between nodes | Relay race baton |
| **Checkpoints** | Saves state after every step by `thread_id` | Saving a video game |
| **Human in the Loop** | Ask before money, promises, or writes | Accountant prepares, you sign |
| **`interrupt()` / `resume`** | Pause graph with question; resume with answer | File waiting on manager's desk |
| **Approval Graph** | No path to saving except via approval | Cheque with a signature box |

---

## Setup & Running in VS Code

### 1. Create Virtual Environment & Install Packages
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate

pip install langchain langchain-groq langgraph langchain-core chromadb python-dotenv pydantic
```

### 2. Configure `.env`
Create a `.env` file in the project root (already ignored by `.gitignore`):
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Program
```bash
cd day7
python task7.py
```

---

## Automated Demo Scenarios Included in `task7.py`
When executed, `task7.py` automatically verifies all 5 paths before opening interactive CLI mode:
1. **FAQ Query**: Routes through `faq_agent` (`search_faq` + `get_price`).
2. **Greeting**: Routes cleanly to `other`.
3. **Valid Order (`yes`)**: Pauses at `owner_approval`, resumes with `Command(resume="yes")`, and appends the confirmed row to `data/orders.csv`.
4. **Valid Order (`no`)**: Pauses at `owner_approval`, resumes with `Command(resume="no")`, sends polite decline, and does **not** touch `data/orders.csv`.
5. **Invalid Item (`"3 donuts for Friday"`)**: Caught cleanly in `sales` before bothering the owner.
