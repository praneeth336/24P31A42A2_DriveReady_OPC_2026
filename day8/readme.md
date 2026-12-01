# Day 8 · An AI Workforce with a Supervisor

## Overview
Day 8 completes **Level 3 (Multi-Agent Systems)** by uniting all previous days into a **supervised AI workforce**:
- **3 Specialist Roles**: **Marketing**, **Sales & Support**, and **Operations**.
- **Hub-and-Spoke Supervisor**: Coordinates who works next using fast code rules first and structured LLM judgement second.
- **Safety Guarantees**: Enforces human-in-the-loop **owner approval** (`interrupt` / `Command(resume=...)`), prevents infinite loops with `recursion_limit`, and logs every action and decision reason to `team.log`.

---

## Core Concepts (Simple & Clear)

### 1. Design from the Owner's Problems
Start by asking where the owner loses time or money, then group problems into clear one-sentence roles:
- **Marketing**: Drafts social posts and offers (*"No time to post offers"*).
- **Sales & Support**: Answers repeated FAQs and collects orders (*"Same questions all day; orders lost in chat"*).
- **Operations**: Records approved orders and writes invoices (*"Typing invoices late at night"*).

> **Analogy**: A **doctor diagnoses before prescribing**. Listing pain points is the diagnosis; the three roles are the prescription.

### 2. Role Cards (One-Page Job Descriptions)
Before writing code, define each agent's **Job, Tools, Reads, Writes, Approval Gate, and Never Rules**:

| | Marketing | Sales & Support | Operations |
| :--- | :--- | :--- | :--- |
| **Job** | Draft promo posts for the owner | Answer FAQs & validate orders | Save approved orders & invoice |
| **Tools** | None (writing only) | `get_price`, `is_open`, `search_faq` | `save_order` |
| **Reads** | `message` | `message` | `order` |
| **Writes** | `post`, `reply`, `done` | `order`, `reply`, `done` | `invoice`, `reply`, `done` |
| **Approval?** | Draft only (owner posts) | No (only prepares draft) | Yes (`owner_approval` first) |
| **Never** | Invent prices or offers | Save orders directly | Invent orders or skip approval |

> **Analogy**: A **cricket team sheet**—everyone knows their position before the match so two players don't chase the same ball.

### 3. Shared-State Contract (`TeamState`)
Every important key in `TeamState` has **one clear writer** so agents never overwrite each other:
- `order` ← written ONLY by **Sales**
- `post` ← written ONLY by **Marketing**
- `approved` ← written ONLY by **Owner Approval**
- `invoice` ← written ONLY by **Operations**
- `next` ← written ONLY by **Supervisor**

> **Analogy**: A **college attendance register**—only the teacher writes attendance; everyone else reads it.

### 4. Supervisor Pattern (Hub & Spokes)
Agents never call each other directly. Every worker finishes its job and reports back to the **supervisor**:
```text
START ──▶ supervisor
            ├── "marketing"  ──▶ marketing ──────────────────▶ supervisor
            ├── "sales"      ──▶ sales ──────────────────────▶ supervisor
            ├── "operations" ──▶ owner_approval [interrupt()]
            │                      ├── "yes" ──▶ operations ─▶ supervisor
            │                      └── "no"  ──▶ decline ────▶ supervisor
            └── "FINISH" ────▶ END
```
> **Analogy**: A **head chef** or **cricket captain** directing stations/bowlers and deciding when the job is complete.

### 5. Rules in Code First, Model Judgement Second
Inside `supervisor(state)`:
1. **Hard Code Rules (Instant & Free)**:
   - `"approved" in state` → `FINISH`
   - `"marketing" in done` → `FINISH`
   - `"sales" in done and not state.get("order")` → `FINISH`
   - `state.get("order") and "operations" not in done` → `operations` (routes through `owner_approval`)
2. **Model Judgement (Structured `Decision(next, reason)`)**:
   - Used only when human language ambiguity exists (e.g., deciding whether an incoming text is for `marketing`, `sales`, or `operations`).
> **Analogy**: A **traffic signal + traffic police officer**—automated lights handle predictable flow; the officer steps in for judgement calls.

### 6. Loops & `recursion_limit`
Because a supervisor graph is a loop, a confused model could bounce between agents forever.
- Pass `"recursion_limit": 15` as a **top-level key** in `config` (not inside `"configurable"`).
- Catch `GraphRecursionError` and respond politely.
- Prevent loops proactively using the `done` list and deterministic code rules.
> **Analogy**: A **fuse in your house**—cuts power safely before wiring overheats.

### 7. Logging (`team.log`)
Python's `logging` records every supervisor choice (`reason`), extracted order, owner decision, and invoice to `team.log` and console—**never logging secrets or API keys**.
> **Analogy**: An **aeroplane's black box**—records every step so you can inspect exactly what happened later.

---

## Day 8 Summary in One Table

| Idea | One-Line Summary | Real-World Analogy |
| :--- | :--- | :--- |
| **Design from Problems** | Pain points → groups → clear roles | Diagnose before prescribing |
| **Role Cards** | Job, tools, reads, writes, approval, never | Cricket team sheet |
| **State Contract** | One writer per important key | College attendance register |
| **Supervisor** | Hub that picks next worker; everyone reports back | Head chef / cricket captain |
| **Hybrid Decisions** | Code rules first, LLM judgement second | Traffic signal + police officer |
| **Recursion Limit** | Top-level step cap catching runaway loops | Electrical fuse |
| **Logging** | Timestamped decisions and reasons in `team.log` | Aeroplane black box |

---

## Program Walkthrough (`task8.py`)

`task8.py` combines the full 4-layer architecture (`tools` → `agents` → `team` → `app`) into a clean, self-contained script compatible with both **VS Code** (`.env`) and **Google Colab** (`userdata`):
1. **Logging & Setup**: Configures `team.log` and loads `GROQ_API_KEY` / `agent1`.
2. **Tools Layer**: Persistent ChromaDB RAG (`search_faq` with safe fallback), `get_price`, `is_open`, and `save_order` (`data/orders.csv`).
3. **Agent Nodes**: `sales` (with `OrderCheck`), `marketing`, `owner_approval` (`interrupt`), `operations` (invoice + save), and `decline`.
4. **Supervisor & Graph**: `TeamState`, `supervisor`, hub-and-spoke routing, and `InMemorySaver`.
5. **Sign-Off Tests & CLI**: Automated verification of all 5 scenarios followed by interactive chat.

---

## How to Run in VS Code
```bash
# Activate virtual environment
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Mac / Linux

cd day8
python task8.py
```

---

## Multi-Agent Sign-Off Scenarios Verified
1. **Policy FAQ (`"Do you deliver?"`)**: `supervisor -> sales -> FINISH` (no approval needed).
2. **Approved Order (`"I'm Ravi, 2 eggless plum cakes for 24 Dec"` + `"yes"`)**: `supervisor -> sales -> supervisor -> owner_approval -> operations -> supervisor -> FINISH` (saves to `data/orders.csv` & prints Invoice).
3. **Declined Order (`"I'm Sravani, 2 eggless plum cakes for 24 Dec"` + `"no"`)**: `owner_approval -> decline -> supervisor -> FINISH` (nothing saved).
4. **Owner Marketing Request (`"Owner: write a Diwali post for our plum cakes"`)**: `supervisor -> marketing -> FINISH` (drafts warm post).
5. **Unsupported Item (`"3 donuts for Friday"`)**: `sales` asks politely for valid menu items without bothering the owner.
