"""
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

# ---------- Sample data (apni asli class timings baad mein daal dena) ----------
SCHEDULE = {
    "python": "Mon & Wed, 7-9 PM",
    "langchain": "Sat, 3-6 PM",
}

GLOSSARY = {
    "agent": "An LLM that uses tools in a loop",
    "tool": "A function the model can call",
}


# ---------- Tools ----------
@tool
def course_schedule(course: str) -> str:
    """Get the class timing for a course, e.g. 'python'."""
    return SCHEDULE.get(course.lower(), "Course not found")


@tool
def define_term(term: str) -> str:
    """Explain an AI term in one simple line."""
    return GLOSSARY.get(term.lower(), "Not in glossary")


@tool
def study_hours(topics: int, hours_per_topic: float) -> str:
    """Estimate total study hours for a plan."""
    return f"{topics * hours_per_topic} hours in total"


# ---------- Model (timeout + retries taake 504 error se bacha ja sake) ----------
model = init_chat_model(
    "groq:openai/gpt-oss-20b",
    thinking_level="low",   # kam sochna = tez jawab
    timeout=120,            # server ko zyada waqt do
    max_retries=2,          # 5 ki zaroorat nahi
)

SYSTEM_PROMPT = """You are a friendly Agentic AI teacher.
Use the tools for timings, definitions and study hours.
Keep answers short and simple for beginners."""

# ---------- Agent ----------
agent = create_agent(
    model="groq:openai/gpt-oss-20b",
    tools=[course_schedule, define_term, study_hours],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),  # memory
)

config = {"configurable": {"thread_id": "student-1"}}


def ask(text: str):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config,
    )

    # Is sawal ke dauran kaunse tools chale, wo dikhao
    # (checkpointer ki wajah se list mein purani baatein bhi hoti hain,
    # isliye aakhri user message ke baad wale messages dekhte hain)
    messages = result["messages"]
    last_user = max(i for i, m in enumerate(messages) if m.type == "human")
    tools_used = [
        call["name"]
        for m in messages[last_user:]
        if m.type == "ai"
        for call in m.tool_calls
    ]

    print("Q:", text)
    print("Tools used:", tools_used or "none")
    print("A:", messages[-1].text)
    print("-" * 40)


ask("Hi, I'm Ali. When is the LangChain class?")
ask("What is an agent?")
ask("I have 5 topics, 1.5 hours each. Total time?")
ask("What's my name?")  # memory test
"""