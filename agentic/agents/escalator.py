"""
Escalation handling agent implementation.
"""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Command

from agentic.agents.base import BaseAgent, CommandBuilder
from agentic.agents.constants import ORCHESTRATOR_AGENT_NAME
from agentic.agents.states import AgentState, EscalationResult


class EscalationAgent(BaseAgent):
    """
    Agent responsible for escalating unresolved tickets.
    
    Analyzes failed resolution attempts and prepares comprehensive
    escalation reports for human support teams.
    """
    
    SYSTEM_PROMPT = """
    You are an escalation specialist handling tickets that couldn't be resolved automatically.
    
    ESCALATION REQUIREMENTS:
    1. Clearly state WHY the ticket cannot be resolved automatically
    2. Identify WHAT additional information or action is needed
    3. Provide CONTEXT from all available sources (ticket, history, articles)
    4. Set appropriate URGENCY level
    
    URGENCY LEVELS:
    - critical: Service outage, security issue, financial impact, multiple affected users
    - high: Single user blocked from core functionality, imminent event issue
    - medium: Feature request, complex question, policy clarification
    - low: General inquiry, feedback, non-urgent account changes
    
    ESCALATION QUALITY:
    - Be specific about missing information or system limitations
    - Include relevant article references that didn't fully resolve the issue
    - Note any user preferences or patterns from history
    """
    
    USER_PROMPT = """
    Escalate this unresolved ticket:
    
    --- TICKET ---
    {ticket_text}
    
    --- METADATA ---
    {ticket_metadata}
    
    --- ATTEMPTED RESOLUTION ---
    {resolution_text}
    
    --- CONTEXT CONSULTED ---
    Knowledge Articles: {relevant_articles}
    User Preference: {user_preference}
    
    Provide escalation reason and urgency level.
    """
    
    def __init__(self, llm):
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("user", self.USER_PROMPT)
        ])
        super().__init__(llm, self.prompt)
    
    def __call__(self, state: AgentState) -> Command[Literal[ORCHESTRATOR_AGENT_NAME]]:
        """
        Generate escalation report for unresolved ticket.
        """
        chain = self._create_chain(EscalationResult)
        
        result = chain.invoke({
            "ticket_text": state["ticket_text"],
            "ticket_metadata": state["ticket_metadata"],
            "resolution_text": state.get("resolution_text", "No resolution attempted"),
            "relevant_articles": state.get("relevant_articles", "No articles found"),
            "user_preference": state.get("user_preference", "No preferences recorded")
        })
        
        return CommandBuilder.create_update_command(
            goto=ORCHESTRATOR_AGENT_NAME,
            escalation_reason=result.escalation_reason,
            urgency_level=result.urgency_level
        )