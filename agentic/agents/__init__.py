"""
Agentic AI agents module.

This module exports all available agent classes for the ticket processing system.
The agents are organized in a hierarchical structure with fetchers in a subdirectory.
"""

# Core agents
from .orchestrator import OrchestratorAgent
from .classifier import ClassifierAgent  
from .resolver import ResolutionAgent  
from .escalator import EscalationAgent
from .memory_updater import MemoryUpdaterAgent

# Fetcher agents (from fetchers subdirectory)
from .fetchers.ticket_fetcher import TicketFetcherAgent
from .fetchers.reservation_fetcher import ReservationFetcherAgent
from .fetchers.articles_fetcher import ArticlesFetcherAgent

# Define __all__ to control what is exported
__all__ = [
    # Core agents
    "OrchestratorAgent",
    "ClassifierAgent", 
    "ResolutionAgent",  
    "EscalationAgent",
    "MemoryUpdaterAgent",
    
    # Fetcher agents
    "TicketFetcherAgent",
    "ReservationFetcherAgent",
    "ArticlesFetcherAgent",
]