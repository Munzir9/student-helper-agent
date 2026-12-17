"""
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.agents.structured_output import ToolStrategy

load_dotenv()

model = init_chat_model(
    "groq:openai/gpt-oss-20b",
    timeout=60,
    max_retries=5,
)

@tool
def study_hours(topics: int, hours_per_topic: float) -> str:
    """Estimate total study hours for a plan."""
    return f"{topics * hours_per_topic} hours in total"

class StudyPlan(BaseModel):
    topics: list[str] = Field(description="Topics in order")
    hours_per_topic: float
    total_hours: float
    tip: str = Field(description="One motivating tip")

planner = create_agent(
    model="groq:openai/gpt-oss-20b",   # jo model aap use kar rahe hain
    tools=[study_hours],
    system_prompt="You create short study plans.",
    response_format=ToolStrategy(StudyPlan),
)

r = planner.invoke(
    {"messages": [{"role": "user",
                   "content": "Plan LangChain basics, 1 hour per topic"}]}
)

plan = r["structured_response"]
print(type(plan))
print("Topics:", plan.topics)
print("Total hours:", plan.total_hours)
print("Tip:", plan.tip)
"""