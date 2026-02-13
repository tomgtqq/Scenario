"""
Base classes and mixins for agent implementations.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, Optional, TypeVar

from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command
from pydantic import BaseModel

from agentic.agents.constants import ORCHESTRATOR_AGENT_NAME
from agentic.agents.states import AgentState

T = TypeVar('T', bound=BaseModel)


class BaseAgent(ABC, Generic[T]):
    """Abstract base class for all agents."""
    
    def __init__(self, llm: BaseLanguageModel, prompt: ChatPromptTemplate):
        self.llm = llm
        self.prompt = prompt
    
    @abstractmethod
    def __call__(self, state: AgentState) -> Command:
        """Execute the agent's core logic."""
        pass
    
    def _create_chain(self, response_model: type[T]):
        """Create a structured output chain."""
        return self.prompt | self.llm.with_structured_output(response_model)


class FetcherAgentMixin:
    """Mixin for agents that use React agent with tools."""
    
    def _create_react_agent(self, llm, tools, response_format):
        """Create a React agent with consistent configuration."""
        return create_react_agent(
            model=llm,
            tools=tools,
            response_format=response_format,
            prompt="You are a precise data fetching agent. Always use the available tools to fetch data."
        )
    
    def _extract_structured_response(self, result: Dict[str, Any]) -> Any:
        """Safely extract structured response from React agent result."""
        if "structured_response" not in result:
            raise ValueError("Agent did not return a structured response")
        return result["structured_response"]


class CommandBuilder:
    """Helper class for building consistent Command objects."""
    
    @staticmethod
    def create_update_command(
        goto: str = ORCHESTRATOR_AGENT_NAME,
        **updates
    ) -> Command:
        """Create a standardized command with updates."""
        return Command(
            goto=goto,
            update={k: v for k, v in updates.items() if v is not None}
        )