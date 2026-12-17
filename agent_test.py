"""
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

SCHEDULE = {
    "python": "Mon & Wed, 7-9 PM",
    "langchain": "Sat, 3-6 PM",
}

@tool
def course_schedule(course: str) -> str:
    """Get the class timing for a course, e.g. 'python'."""
    return SCHEDULE.get(course.lower(), "Course not found")

agent = create_agent(
    model="groq:openai/gpt-oss-20b",
    tools=[course_schedule],
    system_prompt="You are a friendly AI teacher. Use tools for class timings. Keep answers short.",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "When is the LangChain class?"}]}
)

for m in result["messages"]:
    print(type(m).__name__, "->", m.text) 

"""    