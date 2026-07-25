# Clinic Operations Manager

A RAG-powered clinic receptionist agent built with LangChain. It answers patient questions using the clinic's own documents and handles appointment booking, rescheduling, and cancellation through natural conversation.

## What it does
- **Answers questions** about clinic timings, doctor availability, consultation fees, and appointment policy — using Retrieval-Augmented Generation (RAG) over the clinic's own knowledge base documents.
- **Books appointments** — collects patient name, issue/doctor needed, date, and preferred timing, then creates a request.
- **Reschedules appointments** — moves an existing request to a new date/time.
- **Cancels appointments** — creates a cancellation request.
- **Confirms every action** — sends a clear confirmation message after each request, without ever falsely claiming the appointment is confirmed with the doctor (only the clinic can confirm that).

## How it works
1. Clinic documents (timings, doctor availability, fees, appointment policy) are chunked and embedded locally using a sentence-transformers model.
2. Chunks are stored in a Chroma vector database.
3. A LangChain ReAct agent receives the user's message and decides whether to:
   - call `clinic_knowledge_search` to retrieve an answer from the knowledge base, or
   - call an appointment tool (`schedule_appointment`, `reschedule_appointment`, `cancel_appointment`) followed by `send_confirmation`.
4. The agent replies conversationally based on the tool's result.

## Tech stack
Python, LangChain, RAG (Chroma + HuggingFace embeddings), OpenRouter LLM API

## Project structure
```
clinic-ops-manager/
├── main.py                  # the agent (run this)
├── requirements.txt
├── .env.example
├── knowledge_base/
│   ├── appointment_policy.txt
│   ├── clinic_timings.txt
│   ├── doctors_availability.txt
│   └── service_fees.txt
└── notebooks/                # development journey, in order
    ├── 01_langchain_core.ipynb   # tool-calling basics
    ├── 02_rag.ipynb              # building the RAG pipeline
    └── 03_react_agent.ipynb      # combining both into the final agent
```

The `notebooks/` folder documents how this project was built step by step — from basic tool calling, to RAG, to the final combined ReAct agent. `main.py` is the clean, production-style version of `03_react_agent.ipynb`.

## Setup

```bash
git clone <this-repo-url>
cd clinic-ops-manager
pip install -r requirements.txt
```

Create a `.env` file (copy `.env.example`) and add your own key:
```
OPENROUTER_API_KEY=your_key_here
```

Run it:
```bash
python main.py
```

## Example conversation
```
You: Are you open on Sundays?
Assistant: No, the clinic is closed on Sundays. Regular hours are Monday to Saturday, 9 AM–7 PM.

You: I want a dermatology appointment for tomorrow evening
Assistant: Could I get your name, please?

You: Priya Sharma
Assistant: Thanks, Priya. Your dermatology appointment request for tomorrow evening
has been received — you'll be notified once the clinic confirms it with the doctor.
```
## Demo
![Demo conversation](demo-screenshot.png)

## Notes
This is a portfolio project — appointment requests are simulated (returned as structured data) rather than written to a real booking system or database.
