# Day 8 · An AI Workforce with a Supervisor (Car Showroom Edition)

## Overview
Day 8 completes **Level 3 (Multi-Agent Systems)** for the **AI Car Showroom Assistant**, unifying Days 1–7 into a **supervised 3-agent workforce**:
- **3 Specialist Roles**: **Marketing**, **Sales & Support**, and **Operations**.
- **Hub-and-Spoke Supervisor**: Coordinates who works next using deterministic code rules first and structured LLM judgement second.
- **Safety Guarantees**: Enforces **manager approval** (`interrupt` / `Command(resume=...)`), prevents runaway loops with `recursion_limit`, and logs every decision and action to `team.log`.

---

## Core Concepts (Simple & Clear)

### 1. Design from the Showroom Manager's Problems
- **Marketing**: Drafts promotional posts and festive offers (*"No time to post showroom offers"*).
- **Sales & Support**: Answers vehicle specs/pricing/FAQ queries and validates enquiries (*"Same policy questions all day; enquiries lost in chat"*).
- **Operations**: Saves approved enquiries to `data/enquiries.csv` and prepares a **Showroom Enquiry Slip** (*"Preparing quotation slips late at night"*).

### 2. Role Cards (One-Page Job Descriptions)
| | Marketing | Sales & Support | Operations |
| :--- | :--- | :--- | :--- |
| **Job** | Draft promo posts for the showroom | Answer specs/FAQs & validate `CarEnquiry` | Save approved enquiries & issue slip |
| **Tools** | None (writing only) | `get_car_details`, `get_car_price`, `is_showroom_open`, `search_showroom_faq` | `save_enquiry` |
| **Reads** | `message` | `message` | `enquiry` |
| **Writes** | `post`, `reply`, `done` | `enquiry`, `reply`, `done` | `quotation`, `reply`, `done` |
| **Approval?** | Draft only (manager posts) | No (only validates draft) | Yes (`manager_approval` first) |
| **Never** | Invent prices or discounts | Save enquiries directly | Invent enquiries or skip approval |

### 3. Shared-State Contract (`ShowroomTeamState`)
One writer per important key prevents agents from overwriting each other:
- `enquiry` ← written ONLY by **Sales**
- `post` ← written ONLY by **Marketing**
- `approved` ← written ONLY by **Manager Approval**
- `quotation` ← written ONLY by **Operations**
- `next` ← written ONLY by **Supervisor**

### 4. Hub-and-Spoke Supervisor Pattern
```text
START ──▶ supervisor
            ├── "marketing"  ──▶ marketing ────────────────────▶ supervisor
            ├── "sales"      ──▶ sales ────────────────────────▶ supervisor
            ├── "operations" ──▶ manager_approval [interrupt()]
            │                      ├── "yes" ──▶ operations ───▶ supervisor
            │                      └── "no"  ──▶ decline ──────▶ supervisor
            └── "FINISH" ────▶ END
```

### 5. Rules in Code First, Model Judgement Second
Inside `supervisor(state)`:
1. **Hard Code Rules (Instant & Free)**:
   - `"approved" in state` → `FINISH`
   - `"marketing" in done` → `FINISH`
   - `"sales" in done and not state.get("enquiry")` → `FINISH`
   - `state.get("enquiry") and "operations" not in done and "decline" not in done` → `operations` (routes through `manager_approval`)
2. **Model Judgement (`Decision(next, reason)`)**:
   - Used for initial request classification (`marketing`, `sales`, `operations`, or `FINISH`) with a short logged reason.

### 6. Loops (`recursion_limit`) & Logging (`team.log`)
- `"recursion_limit": 15` is passed as a top-level config key; `GraphRecursionError` returns a polite fallback reply.
- Python's `logging` records timestamped supervisor decisions, sales extractions, manager approvals, and operations slips in `team.log` (never logging API keys).

---

## How to Run in VS Code
```bash
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Mac / Linux

cd day8
python task8.py
```

---

## Multi-Agent Sign-Off Scenarios Verified
1. **Policy & Price FAQ**: `supervisor -> sales -> FINISH` (returns exchange policy + Hyundai Creta price range).
2. **Complete Enquiry (`yes`)**: `supervisor -> sales -> supervisor -> operations -> manager_approval(yes) -> operations -> supervisor -> FINISH` (saves to `data/enquiries.csv` & issues Quotation Slip).
3. **Complete Enquiry (`no`)**: `manager_approval(no) -> decline -> supervisor -> FINISH` (nothing saved).
4. **Manager Marketing Post**: `supervisor -> marketing -> supervisor -> FINISH` (drafts Tata Nexon EV Diwali post).
5. **Unsupported Car (`"BMW X5"`)**: `sales` lists available showroom models (`Tata Nexon`, `Hyundai Creta`, `Maruti Suzuki Swift`, `Mahindra Thar`) without interrupting the manager.
