"""
Student Helper Agent: LangChain v1 project (saara kaam ek file mein)

Is file mein:
  Part 1-4: purane test scripts (comment kar diye, ab zaroorat nahi)
  Part 5  : tools (3 tools, ab active)
  Part 6  : agent + memory (active)
  Part 7  : structured output / StudyPlan (active)
"""

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware

load_dotenv()

# Apna Groq model yahan likhein (console.groq.com/docs/models se check karein)
MODEL_NAME = "groq:openai/gpt-oss-120b"


# ======================================================================
# PART 1 · test.py : model ko seedha invoke karna  (COMMENTED)
# ======================================================================
# model = init_chat_model(MODEL_NAME)
# reply = model.invoke("Explain an AI agent in one line")
# print(reply.content)


# ======================================================================
# PART 2 · messages_test.py : System + Human messages  (COMMENTED)
# ======================================================================
# model = init_chat_model(MODEL_NAME)
# messages = [
#     SystemMessage("You are a friendly Python teacher. Answer in one short line."),
#     HumanMessage("What is a list?"),
# ]
# response = model.invoke(messages)
# print(type(response))
# print(response.text)


# ======================================================================
# PART 3 · tools_test.py : tool ko model se bind karna  (COMMENTED)
# ======================================================================
# # Part A: tool ko akela chala kar dekho
# print(course_schedule.invoke({"course": "langchain"}))
#
# # Part B: model ko tool dikhao
# model = init_chat_model(MODEL_NAME)
# model_with_tools = model.bind_tools([course_schedule])
# response = model_with_tools.invoke("When is the LangChain class?")
# print(response.tool_calls)
# print(repr(response.text))
# (course_schedule tool neeche Part 5 mein define hai)


# ======================================================================
# PART 4 · agent_test.py : pehla agent, sirf ek tool  (COMMENTED)
# Ab iski jagah Part 6 ka bada agent use ho raha hai.
# ======================================================================
# simple_agent = create_agent(
#     model=MODEL_NAME,
#     tools=[course_schedule],
#     system_prompt="You are a friendly AI teacher. Use tools for class timings. Keep answers short.",
# )
# result = simple_agent.invoke(
#     {"messages": [{"role": "user", "content": "When is the LangChain class?"}]}
# )
# for m in result["messages"]:
#     print(type(m).__name__, "->", m.text)


# ======================================================================
# PART 5 · Tools (ACTIVE)
# ======================================================================
SCHEDULE = {
    "python": "Mon & Wed, 7-9 PM",
    "langchain": "Sat, 3-6 PM",
}

GLOSSARY = {
    "agent": "An LLM that uses tools in a loop",
    "tool": "A function the model can call",
}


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


QUIZ = {
    "agent": "Q: In one line, what is an AI agent? (Hint: model + tools in a loop)",
    "tool": "Q: Why do we write a clear docstring for a @tool function?",
    "memory": "Q: Which two things do we need to give an agent memory?",
}

@tool
def quiz_question(topic: str) -> str:
    """Give one quiz question on an AI topic, e.g. 'agent', 'tool' or 'memory'."""
    return QUIZ.get(topic.lower(), "No quiz question for this topic yet")


# ======================================================================
# PART 6 · Student Helper Agent + memory (ACTIVE)
# ======================================================================
SYSTEM_PROMPT = """You are a friendly Agentic AI teacher.
Use the tools for timings, definitions and study hours and quiz questions.
Keep answers short and simple for beginners."""

agent = create_agent(
    model=MODEL_NAME,
    tools=[course_schedule, define_term, study_hours,quiz_question],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),  # memory
)

config = {"configurable": {"thread_id": "student-1"}}


def ask(text: str):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config,
    )
    print("Q:", text)
    print("A:", result["messages"][-1].text)
    print("-" * 40)

SUMMARY_PROMPT = """Summarize the conversation below in a few lines.
ALWAYS keep the user's name and any personal facts they shared.

Conversation:
{messages}
"""    

summary_agent = create_agent(
    model=MODEL_NAME,
    tools=[course_schedule, define_term, study_hours, quiz_question],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model=MODEL_NAME,           # summary bhi isi model se banega
            trigger=("messages", 8),    
            keep=("messages", 4), 
            summary_prompt=SUMMARY_PROMPT,     
        ),
    ],
)

summary_config = {"configurable": {"thread_id": "summary-test"}}

def ask_summary(text: str):
    result = summary_agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        summary_config,
    )
    print("Q:", text)
    print("A:", result["messages"][-1].text)
    print("Total messages in state:", len(result["messages"]))
    print("-" * 40)


# ======================================================================
# PART 7 · Structured output: StudyPlan (ACTIVE)
# Groq mein JSON mode + tools saath nahi chalte, isliye ToolStrategy.
# ======================================================================
class StudyPlan(BaseModel):
    topics: list[str] = Field(description="Topics in order")
    hours_per_topic: float
    total_hours: float
    tip: str = Field(description="One motivating tip")


planner = create_agent(
    model=MODEL_NAME,
    tools=[study_hours],
    system_prompt=("You create short study plans. "
        "NEVER ask the user questions. "
        "If details are missing, assume 5 topics and make the plan immediately. "
        "Always return the final plan using the required structure."),
    response_format=ToolStrategy(StudyPlan),
)


def make_plan(request: str) -> StudyPlan:
    r = planner.invoke({"messages": [{"role": "user", "content": request}]})
    return r["structured_response"]


# ======================================================================
# RUN
# ======================================================================
#if __name__ == "__main__":
    # --- Student Helper chat (memory test samet) ---
    #ask("Hi, I'm Ali. When is the LangChain class?")
    #ask("What is an agent?")
    #ask("I have 5 topics, 1.5 hours each. Total time?")
    #ask("What's my name?")  # memory test
    #ask("Give me a quiz question on memory")

    # --- StudyPlan (structured output) ---
    #plan = make_plan("Plan LangChain basics: 5 topics, 1 hour per topic")
    #print(type(plan))
    #print("Topics:", plan.topics)
    #print("Hours per topic:", plan.hours_per_topic)
    #print("Total hours:", plan.total_hours)
    #print("Tip:", plan.tip)

#def ask_stream(text: str):
#    print("Q:", text)
#    print("A: ", end="")
#    for chunk in agent.stream(
#        {"messages": [{"role": "user", "content": text}]},
#        config=config,
#        stream_mode="messages",
#        version="v2",
#    ):
#        if chunk["type"] == "messages":
#            token, metadata = chunk["data"]
#            if metadata.get("langgraph_node") == "model" and token.text:
#                print(token.text, end="", flush=True)
#    print("\n" + "-" * 40)

#if __name__ == "__main__":
#    ask("Hi, I'm Ali. Give me a quiz question on memory")
#    ask("What's my name?")            # normal call se memory test
#    ask_stream("What's my name?")     # streaming se memory test


if __name__ == "__main__":
    ask_summary("Hi, I'm Ali. When is the LangChain class?")
    ask_summary("What is an agent?")
    ask_summary("What is a tool?")
    ask_summary("Give me a quiz question on memory")
    ask_summary("I have 4 topics, 2 hours each. Total time?")
    ask_summary("What's my name?")   # asli test