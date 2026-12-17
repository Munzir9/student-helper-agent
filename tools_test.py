"""
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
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

# Part A: tool ko akela chala kar dekho
print(course_schedule.invoke({"course": "langchain"}))

# Part B: model ko tool dikhao
model = init_chat_model("groq:openai/gpt-oss-20b")
model_with_tools = model.bind_tools([course_schedule])

response = model_with_tools.invoke("When is the LangChain class?")
print(response.tool_calls)
print(repr(response.text))
"""