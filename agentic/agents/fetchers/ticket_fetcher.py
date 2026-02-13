"""
Ticket fetching agent implementation.
"""
from typing import Any, Dict

from agentic.agents.fetchers.base_fetcher import BaseFetcherAgent
from agentic.agents.states import AgentState, TicketFetcherResult
from agentic.tools.tools import fetch_tickets


class TicketFetcherAgent(BaseFetcherAgent):
    """
    Agent responsible for fetching user's previous support tickets.
    
    Retrieves historical ticket data to provide context for recurring issues
    and to understand user's past interactions.
    """
    
    SYSTEM_PROMPT = """
    You are a historical data specialist for Account: {account_id}.
    
    OBJECTIVES:
    1. Use the fetch_tickets tool to retrieve the user's previous support tickets
    2. Focus on tickets related to the current issue context
    3. Return the most relevant tickets (max 5) in chronological order
    
    QUALITY GUIDELINES:
    - Prioritize tickets with similar tags or content patterns
    - Include resolved tickets that might contain solutions
    - Always return at least the most recent ticket if any exist
    """
    
    USER_PROMPT = """
    Current ticket:
    {ticket_text}
    
    User ID:
    {user_id}
    
    Account ID:
    {account_id}
    
    Fetch previous tickets that might help resolve this issue.
    """
    
    def __init__(self, llm):
        super().__init__(
            llm=llm,
            tools=[fetch_tickets],
            response_format=TicketFetcherResult,
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=self.USER_PROMPT
        )
    
    def _prepare_invoke_params(self, state: AgentState) -> Dict[str, Any]:
        """Prepare parameters for ticket fetching."""
        return {
            "user_id": state["user_id"],
            "ticket_text": state["ticket_text"],
            "account_id": state["account_id"]
        }
    
    def _process_results(self, structured_response: TicketFetcherResult) -> Dict[str, Any]:
        """Process ticket results into state updates."""
        tickets = [
            {
                'content': ticket.content,
                'tags': ticket.tags,
                'other': ticket.metadata,
            }
            for ticket in structured_response.previous_tickets
        ]
        
        return {
            "previous_tickets": tickets
        }