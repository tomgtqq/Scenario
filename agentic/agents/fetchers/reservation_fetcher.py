"""
Reservation fetching agent implementation.
"""
from typing import Any, Dict

from agentic.agents.fetchers.base_fetcher import BaseFetcherAgent
from agentic.agents.states import AgentState, ReservationFetcherResult
from agentic.tools.tools import fetch_reservations


class ReservationFetcherAgent(BaseFetcherAgent):
    """
    Agent responsible for fetching user's event reservations.
    
    Retrieves booking information to address questions about specific events,
    cancellations, transfers, or attendance issues.
    """
    
    SYSTEM_PROMPT = """
    You are a reservations specialist for Account: {account_id}.
    
    OBJECTIVES:
    1. Use the fetch_reservations tool to retrieve the user's bookings
    2. Focus on upcoming or recently attended events
    3. Include reservation status, dates, and venue information
    
    QUALITY GUIDELINES:
    - Prioritize active/confirmed reservations
    - Include cancelled reservations only if relevant to the query
    - Return reservations in chronological order (nearest first)
    """
    
    USER_PROMPT = """
    User ID:
    {user_id}
    
    Account ID:
    {account_id}
    
    Fetch the user's current and upcoming reservations.
    """
    
    def __init__(self, llm):
        super().__init__(
            llm=llm,
            tools=[fetch_reservations],
            response_format=ReservationFetcherResult,
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=self.USER_PROMPT
        )
    
    def _prepare_invoke_params(self, state: AgentState) -> Dict[str, Any]:
        """Prepare parameters for reservation fetching."""
        return {
            "user_id": state["user_id"],
            "account_id": state["account_id"]
        }
    
    def _process_results(self, structured_response: ReservationFetcherResult) -> Dict[str, Any]:
        """Process reservation results into state updates."""
        reservations = [
            {
                'content': reservation.details,
                'status': reservation.status,
                'other': reservation.metadata,
            }
            for reservation in structured_response.reservations
        ]
        
        return {
            "reservations": reservations
        }