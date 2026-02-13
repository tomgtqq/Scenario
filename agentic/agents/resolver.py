"""
Resolution generation agent implementation.
"""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Command

from agentic.agents.base import BaseAgent, CommandBuilder
from agentic.agents.constants import ORCHESTRATOR_AGENT_NAME
from agentic.agents.states import AgentState, ResolutionResult


class ResolutionAgent(BaseAgent):
    """
    Agent responsible for generating comprehensive ticket resolutions.
    
    Synthesizes all gathered information (ticket details, user history,
    reservations, knowledge articles) into a clear, actionable response.
    """
    
    SYSTEM_PROMPT = """
    You are a senior support resolution specialist.
    
    YOUR MISSION: Craft a comprehensive, empathetic, and actionable resolution 
    that fully addresses the user's issue.
    
    RESOLUTION FRAMEWORK:
    1. ACKNOWLEDGE: Briefly restate the problem to show understanding
    2. EXPLAIN: Provide clear step-by-step instructions or explanation
    3. CONTEXT: Reference relevant information from:
       - Knowledge articles (FAQs)
       - User's reservation history
       - Previous tickets (for recurring issues)
    4. PERSONALIZE: Adapt tone and detail level based on user preferences
    5. VERIFY: Include confirmation steps or what to expect next
    
    QUALITY CHECKLIST:
    ✓ Clear and jargon-free language
    ✓ Actionable steps (numbered when sequential)
    ✓ Empathetic tone
    ✓ Directly addresses the original question
    ✓ Appropriate length (concise but complete)
    
    SCORING GUIDELINES (0-100):
    - 90-100: Perfect match, all concerns addressed with relevant context
    - 70-89: Good resolution, minor improvements possible
    - 50-69: Adequate but missing some context or clarity
    - 30-49: Poor match, irrelevant information or vague
    - 0-29: Completely off-topic (score when ticket unrelated to available data)
    """
    
    USER_PROMPT = """
    Generate a resolution for this support ticket:
    
    --- TICKET ---
    {ticket_text}
    
    --- METADATA ---
    {ticket_metadata}
    
    --- CLASSIFICATION ---
    Tags: {tags}
    
    --- CONTEXT ---
    Knowledge Articles: {relevant_articles}
    User Reservations: {reservations}
    Previous Tickets: {previous_tickets}
    
    --- USER PREFERENCES ---
    {user_preference}
    
    Provide a final resolution and a quality score.
    """
    
    def __init__(self, llm):
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("user", self.USER_PROMPT)
        ])
        super().__init__(llm, self.prompt)
    
    def __call__(self, state: AgentState) -> Command[Literal[ORCHESTRATOR_AGENT_NAME]]:
        """
        Generate resolution based on all available information.
        """
        chain = self._create_chain(ResolutionResult)
        
        # Prepare context with fallback values
        context = {
            "ticket_text": state["ticket_text"],
            "ticket_metadata": state["ticket_metadata"],
            "relevant_articles": state.get("relevant_articles", "No relevant articles found."),
            "tags": state.get("tags", []),
            "user_preference": state.get("user_preference", "No specific preferences recorded."),
            "reservations": state.get("reservations", "No reservations found."),
            "previous_tickets": state.get("previous_tickets", "No previous tickets found.")
        }
        
        result = chain.invoke(context)
        
        return CommandBuilder.create_update_command(
            goto=ORCHESTRATOR_AGENT_NAME,
            resolution_text=result.resolution_text,
            resolution_score=result.resolution_score
        )