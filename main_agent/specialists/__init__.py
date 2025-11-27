"""Specialists package."""

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm

# Define a dummy root agent for the specialists package to satisfy ADK loader
# This prevents errors if the ADK tries to load this directory as an app.
root_agent = Agent(
    name="specialists_container",
    model=LiteLlm(model="groq/llama-3.3-70b-versatile"),
    description="Container for specialists",
    instruction="This agent serves as a container and should not be called directly. Please switch to 'main_agent'.",
    tools=[]
)

__all__ = ["root_agent"]
