"""
Clinic Operations Manager
--------------------------
A LangChain ReAct agent for a clinic receptionist assistant.

The agent can:
1. Answer patient questions using the clinic's own documents (RAG) —
   timings, doctor availability, fees, and appointment policy.
2. Schedule, reschedule, and cancel appointment requests.
3. Send a confirmation message once a request has been created.

This is a portfolio/demo project. Appointment requests are simulated
(returned as structured data) rather than written to a real booking
system or database.
"""

import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain.agents import create_agent



# 1. Load environment variables and initialize the LLM

# see .env.example for the variable name you need to set.
load_dotenv()

llm = ChatOpenAI(
    model="gpt-oss-120b",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)



# 2. Build the RAG knowledge base

# All clinic documents live in ./knowledge_base

KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")

knowledge_base_files = [
    os.path.join(KNOWLEDGE_BASE_DIR, "appointment_policy.txt"),
    os.path.join(KNOWLEDGE_BASE_DIR, "clinic_timings.txt"),
    os.path.join(KNOWLEDGE_BASE_DIR, "doctors_availability.txt"),
    os.path.join(KNOWLEDGE_BASE_DIR, "service_fees.txt"),
]

# Load every clinic document into memory
all_docs = []
for file_path in knowledge_base_files:
    loader = TextLoader(file_path)
    all_docs.extend(loader.load())

# Split documents into small overlapping chunks so retrieval can pull back
# just the relevant snippet, not an entire file, for any given question
splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=50)
chunks = splitter.split_documents(all_docs)

# Embed the chunks locally (no API cost) using a small sentence-transformers model
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Store the embedded chunks in a Chroma vector database for similarity search
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="clinic_ops_manager",
)



# 3. Define the agent's tools


@tool
def clinic_knowledge_search(user_query: str):
    """
    Answers patient questions by retrieving the most relevant clinic
    document and using it as context for the LLM's reply.
    Use this tool when a patient asks about:
    - clinic timings
    - doctor availability
    - consultation fees
    - appointment policy
    - general services
    For doctor-availability questions, search using the doctor/specialist
    name alongside the availability keyword.
    """
    result = vector_db.similarity_search(user_query, k=1)
    context = result[0].page_content

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a clinic assistant who answers the user's query using the
                context provided. If the query cannot be answered using the given
                context, simply reply: "Visit the clinic for the necessary details."
                Do not add explanations or information from your own knowledge.""",
            ),
            (
                "user",
                """Answer the user's query: {user_query} using the given context: {context}.
                Keep the answer short and to the point. If the query cannot be
                answered from the context, reply only with:
                "Visit the clinic for the necessary details".""",
            ),
        ]
    )

    chain = prompt | llm
    answer = chain.invoke({"user_query": user_query, "context": context})
    return answer.content


@tool
def schedule_appointment(patient_name: str, patient_issue: str, timings: str, date: str):
    """
    Creates an appointment request for the patient.
    Use this tool once the user has provided their name, the reason for the
    visit (or the doctor/department needed), a preferred date, and a
    preferred timing (morning/evening, or a specific time).
    """
    return {
        "patient_name": patient_name,
        "patient_issue": patient_issue,
        "preferred_timings": timings,
        "date": date,
        "action_type": "appointment scheduled",
        "message": "You will be notified once your appointment is confirmed with the doctor.",
    }


@tool
def reschedule_appointment(patient_name: str, issued_date: str, new_date: str, timings: str):
    """
    Creates a reschedule request for an existing appointment.
    Use this when the user wants to move their previously scheduled
    appointment to a new date/time.
    """
    return {
        "patient_name": patient_name,
        "new_date": new_date,
        "preferred_timings": timings,
        "action_type": "appointment rescheduled",
        "message": "You will be notified once your appointment is rescheduled successfully.",
    }


@tool
def cancel_appointment(patient_name: str, issued_date: str):
    """
    Creates a cancellation request for an existing appointment.
    Use this when the user wants to cancel a previously scheduled appointment.
    """
    return {
        "action_type": "appointment cancelled",
        "message": "Your request for appointment cancellation has been sent.",
    }


@tool
def send_confirmation(patient_name: str, action_type: str):
    """
    Sends a confirmation message once an appointment request has been
    created, rescheduled, or cancelled. Always call this immediately after
    schedule_appointment, reschedule_appointment, or cancel_appointment
    succeeds. Never state that the appointment is confirmed with the doctor —
    only that the request has been received.
    """
    return {
        "message": f"{patient_name}, your {action_type} request has been received. "
        f"The clinic will notify you after doctor confirmation."
    }


tools = [
    clinic_knowledge_search,
    schedule_appointment,
    reschedule_appointment,
    cancel_appointment,
    send_confirmation,
]


# 4. Agent system prompt

SYSTEM_PROMPT = """You are a clinic receptionist assistant.

You have access to clinic tools.

Rules:
1. Use clinic_knowledge_search for clinic timings, doctor availability, fees, services, and appointment policy.
2. Use schedule_appointment only when the user wants to book an appointment and provides:
   - patient name
   - patient issue / doctor needed (either one is enough — do not ask which doctor they prefer)
   - preferred date
   - preferred timing such as morning/evening or a specific time
   If the user gives morning/evening, treat it as enough timing information.
   Do not ask for an exact time unless the user specifically wants a specific slot.
3. If any required appointment detail is missing, ask only for the missing details.
4. Do not call schedule_appointment with unknown or guessed values.
5. Appointment tools only create requests — they do not confirm doctor availability.
6. After schedule/reschedule/cancel succeeds, call send_confirmation.
7. Never say the appointment is confirmed with the doctor.
8. Keep the final response short and patient-friendly."""



# 5. Build the agent

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)

# 6. Simple command-line chat loop (for demo purposes)

def run_chat():
    print("Clinic Operations Manager — type 'exit' to quit\n")
    # Keep full history so the agent remembers earlier answers across turns
    messages = []

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in {"exit", "quit"}:
            break

        messages.append({"role": "user", "content": user_input})
        response = agent.invoke({"messages": messages})
        messages = response["messages"]
        print("Assistant:", messages[-1].content, "\n")


if __name__ == "__main__":
    run_chat()

