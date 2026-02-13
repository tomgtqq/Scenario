"""
Ticket classification agent implementation.
"""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Command

from agentic.agents.base import BaseAgent, CommandBuilder
from agentic.agents.constants import ORCHESTRATOR_AGENT_NAME
from agentic.agents.states import AgentState, create_classifier_schema


class ClassifierAgent(BaseAgent):
    """
    Agent responsible for ticket classification and routing decisions.
    
    Analyzes support tickets to:
    1. Assign relevant category tags
    2. Determine if historical ticket data is needed
    3. Determine if reservation data is needed
    4. Self-assess classification confidence
    """
    
    SYSTEM_PROMPT = """
    You are a support ticket classifier for Account: {account_id}.
    
    PRIMARY TASK: Assign the most relevant tags to the ticket from the provided schema.
    
    CLASSIFICATION EXAMPLES:
    - "How to Reserve a Spot for an Event" → Tags: reservation, events, booking, attendance
    - "Changing your Registered Email Address" → Tags: security, account, email, login
    - "Equipment and Rentals" → Tags: equipment, rentals, preparation, liability
    - "Changing the Location of your Subscription" → Tags: location, account, settings, travel
    
    DECISION GUIDELINES:
    1. Tag Assignment:
       - Use your best judgment for ambiguous tickets
       - Select ALL tags that apply (1-4 tags recommended)
       - Be specific rather than generic
    
    2. Historical Ticket Need (0-100):
       - High (70+): Recurring issue, user mentioned past problems, pattern recognition
       - Medium (40-69): Possibly related to previous interactions
       - Low (0-39): New issue, no indication of recurrence
    
    3. Reservation Data Need (0-100):
       - High (70+): Keywords: book, reserve, event, concert, museum, ticket, cancel, transfer
       - Medium (40-69): Implicit booking reference
       - Low (0-39): Account, billing, technical issues unrelated to events
    
    4. Classification Confidence (0-100):
       - High (70+): Clear intent, well-described issue, unambiguous
       - Medium (40-69): Some ambiguity, multiple possible interpretations
       - Low (0-39): Very vague, insufficient information
    """
    
    USER_PROMPT = """
    Classify this support ticket:
    
    --- TICKET CONTENT ---
    {ticket_text}
    
    --- METADATA ---
    {ticket_metadata}
    
    Analyze the ticket and provide:
    1. Relevant tags from the available list
    2. Confidence scores for classification, historical data need, and reservation data need
    """
    
    def __init__(self, llm):
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("user", self.USER_PROMPT)
        ])
        super().__init__(llm, self.prompt)
    
    def __call__(self, state: AgentState) -> Command[Literal[ORCHESTRATOR_AGENT_NAME]]:
        """
        Classify the ticket and update state with results.
        """
        account_id = state["account_id"]
        classifier_schema = create_classifier_schema(account_id)
        
        chain = self._create_chain(classifier_schema)
        
        result = chain.invoke({
            "ticket_text": state["ticket_text"],
            "ticket_metadata": state["ticket_metadata"],
            "account_id": account_id
        })
        
        return CommandBuilder.create_update_command(
            goto=ORCHESTRATOR_AGENT_NAME,
            classification_score=result.classification_score,
            needs_ticket_history_score=result.needs_ticket_history_score,
            needs_reservations_score=result.needs_reservations_score,
            tags=result.tags
        )