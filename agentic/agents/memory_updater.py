"""
Long-term memory management agent implementation.
"""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Command

from agentic.agents.base import BaseAgent, CommandBuilder
from agentic.agents.constants import ORCHESTRATOR_AGENT_NAME
from agentic.agents.states import AgentState, MemoryUpdate


class MemoryUpdaterAgent(BaseAgent):
    """
    Agent responsible for extracting and persisting long-term user memory.
    
    Analyzes support interactions to identify:
    1. User preferences (communication style, technical level)
    2. Successful resolution patterns
    3. Recurring issues worth tracking
    """
    
    SYSTEM_PROMPT = """
    You are a Long-Term Memory Manager for the CultPass support system.
    
    EXTRACTION PRIORITIES:
    1. USER PREFERENCES:
       - Communication style (concise, detailed, casual, formal)
       - Technical expertise level (beginner, intermediate, advanced)
       - Specific requests (email only, avoid calls, etc.)
       - Language preferences
    
    2. SUCCESS PATTERNS:
       - What resolution steps worked well?
       - Which knowledge articles were most helpful?
       - Any workarounds discovered?
    
    3. RECURRING ISSUES:
       - Repeated problems with same feature
       - Frequent cancellation patterns
       - Common confusion points
    
    DECISION RULES:
    - Only update preferences if NEW information is discovered
    - One-sentence summary maximum for resolution_summary
    - should_update = True ONLY when meaningful data exists
    """
    
    USER_PROMPT = """
    Analyze this support interaction for long-term memory:
    
    --- TICKET ---
    {ticket_text}
    
    --- RESOLUTION ---
    {resolution_text}
    
    --- ESCALATION (if any) ---
    {escalation_reason}
    
    Extract any user preferences worth remembering and provide a brief summary.
    """
    
    def __init__(self, llm):
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("user", self.USER_PROMPT)
        ])
        super().__init__(llm, self.prompt)
    
    def __call__(self, state: AgentState) -> Command[Literal[ORCHESTRATOR_AGENT_NAME]]:
        """
        Extract memory updates from completed interaction.
        """
        chain = self._create_chain(MemoryUpdate)
        
        result = chain.invoke({
            "ticket_text": state["ticket_text"],
            "resolution_text": state.get("resolution_text", ""),
            "escalation_reason": state.get("escalation_reason", "")
        })
        
        return CommandBuilder.create_update_command(
            goto=ORCHESTRATOR_AGENT_NAME,
            should_update_preference=result.should_update,
            new_preference=result.new_preference
        )