# Day 7 · VS Code, Hand-offs, and Manager Approval (Car Showroom Edition)

## Overview
Day 7 moves the **AI Car Showroom Assistant** from Google Colab into a persistent **VS Code** project and adds a **Human-in-the-Loop manager approval gate** between customer chat and lead saving.

Built directly on **Days 1–6**:
- Reuses `CARS` (Tata Nexon, Hyundai Creta, Maruti Suzuki Swift, Mahindra Thar), `CarEnquiry`, and 16 `SHOWROOM_FAQS` policies.
- Loads keys from `.env` (`load_dotenv()`) with automatic Colab Secrets fallback.
- Routes FAQs to `faq_agent` and enquiries through **Sales & Support → Manager Approval (`interrupt`) → Operations (`data/enquiries.csv`) / Decline**.

---

## Core Concepts (Simple & Clear)

### 1. From Colab to VS Code
| Feature | Google Colab (Weeks 1) | VS Code (Day 7+) |
| :--- | :--- | :--- |
| **Execution** | Cell-by-cell in browser | `python task7.py` in terminal |
| **API Keys** | Colab Secrets | `.env` file via `load_dotenv()` |
| **Libraries** | `!pip install` per session | `.venv` + `requirements.txt` |
| **Saved Data** | Reset when runtime stops | Stored on disk (`data/enquiries.csv`) |

### 2. When to Split One Agent into Two
Split when one agent has too many tools, conflicting prompts (*warm showroom chat* vs. *strict database writes*), or needs a **human check in between**.
- **Sales & Support (`sales`)**: Validates the customer's `CarEnquiry` and checks fuel compatibility (`Petrol`/`Diesel`/`Electric` vs `CARS`). Invalid requests stop before bothering the manager.
- **Manager Approval (`manager_approval`)**: Reviews a one-line enquiry summary and approves or declines.
- **Operations (`operations`)**: Writes only approved enquiries to `data/enquiries.csv`.

### 3. Hand-off Through State (`ShowroomState`)
Agents pass data via the shared `enquiry` key in `ShowroomState`:
> **Analogy**: A **relay race baton**—Sales writes a Pydantic-validated `CarEnquiry`, and Manager/Operations read that exact shape without guessing.

### 4. Checkpoints & `interrupt()` / `Command(resume=...)`
- Compiling with `InMemorySaver()` saves state after every node under a `thread_id` (*saving a video game*).
- `interrupt({"question": ..., "enquiry": ...})` pauses execution at `manager_approval`.
- `graph.invoke(Command(resume=answer), config)` continues from the paused node (`yes` → `operations`, `no` → `decline`).
- **Rule**: Never put file-saving code *before* `interrupt()` in the same node—put saving in `operations` *after* approval.

---

## Workflow Graph (`task7.py`)

```text
START ──▶ classify
           ├── "faq"     ──▶ faq_agent (search_showroom_faq, get_car_details, get_car_price, is_showroom_open) ──▶ END
           ├── "other"   ──▶ welcome reply ──▶ END
           └── "enquiry" ──▶ sales (CarEnquiry + fuel check)
                               ├── invalid/unsupported ──▶ helpful reply ──▶ END
                               └── valid enquiry ──▶ manager_approval [interrupt()]
                                                       ├── "yes" ──▶ operations (save to data/enquiries.csv) ──▶ END
                                                       └── "no"  ──▶ decline (nothing saved) ──▶ END
```

---

## How to Run in VS Code
```bash
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Mac / Linux

cd day7
python task7.py
```

---

## Automated Verification Scenarios Included
1. **FAQ Query**: Returns test-drive policy + Hyundai Creta price range (`₹11–20 lakh`).
2. **Greeting**: Routes cleanly to `other`.
3. **Valid Enquiry (`yes`)**: Pauses at `manager_approval` for Ravi's Tata Nexon enquiry, resumes with `yes`, and appends 1 row to `data/enquiries.csv`.
4. **Valid Enquiry (`no`)**: Pauses for Sravani's Mahindra Thar enquiry, resumes with `no`, and declines without saving.
5. **Unsupported Car (`"BMW X5 Electric"`)**: Caught safely in `sales` without interrupting the manager.
