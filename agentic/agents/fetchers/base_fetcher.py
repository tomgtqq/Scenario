"""
Base classes for data fetching agents.
"""
from typing import Any, Dict, List, Optional

from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Command
from pydantic import BaseModel

from agentic.agents.base import BaseAgent, CommandBuilder, FetcherAgentMixin
from agentic.agents.constants import ORCHESTRATOR_AGENT_NAME
from agentic.agents.states import AgentState


class BaseFetcherAgent(BaseAgent, FetcherAgentMixin):
    """
    Base class for all data fetching agents.
    
    Provides common functionality for invoking React agents with tools
    and processing structured responses.
    """
    
    def __init__(
        self,
        llm: BaseLanguageModel,
        tools: List[Any],
        response_format: type[BaseModel],
        system_prompt: str,
        user_prompt: str,
    ):
        """
        Initialize the fetcher agent.
        
        Args:
            llm: Language model instance
            tools: List of tools available to the agent
            response_format: Pydantic model for structured output
            system_prompt: System prompt template
            user_prompt: User prompt template
        """
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", user_prompt)
        ])
        super().__init__(llm, self.prompt)
        
        self.agent = self._create_react_agent(
            llm=llm,
            tools=tools,
            response_format=response_format
        )
        self.response_format = response_format
    
    def _prepare_invoke_params(self, state: AgentState) -> Dict[str, Any]:
        """
        Prepare parameters for agent invocation.
        
        Override this method in subclasses.
        """
        raise NotImplementedError
    
    def _process_results(self, structured_response: Any) -> Dict[str, Any]:
        """
        Process structured response into state updates.
        
        Override this method in subclasses.
        """
        raise NotImplementedError
    
    def __call__(self, state: AgentState) -> Command:
        """Execute the fetching logic."""
        try:
            invoke_params = self._prepare_invoke_params(state)
            messages = self.prompt.invoke(invoke_params).messages
            
            result = self.agent.invoke({"messages": messages})
            structured_response = self._extract_structured_response(result)
            
            updates = self._process_results(structured_response)
            return CommandBuilder.create_update_command(
                goto=ORCHESTRATOR_AGENT_NAME,
                **updates
            )
        except Exception as e:
            # Log error appropriately
            print(f"Error in {self.__class__.__name__}: {e}")
            return CommandBuilder.create_update_command(
                goto=ORCHESTRATOR_AGENT_NAME
            )