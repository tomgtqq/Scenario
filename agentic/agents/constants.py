"""
Agent name constants module.

This module defines constant names for all agents to avoid circular imports
and ensure consistent naming across the system.
"""
from typing import Final

# Agent names - used as node identifiers in the graph
ORCHESTRATOR_AGENT_NAME: Final[str] = "orchestrator_agent"
CLASSIFIER_AGENT_NAME: Final[str] = "classifier_agent"
TICKET_FETCHER_AGENT_NAME: Final[str] = "ticket_fetcher_agent"
RESERVATION_FETCHER_AGENT_NAME: Final[str] = "reservation_fetcher_agent"
ARTICLE_FETCHER_AGENT_NAME: Final[str] = "articles_fetcher_agent"
RESOLUTION_AGENT_NAME: Final[str] = "resolution_agent"
ESCALATION_AGENT_NAME: Final[str] = "escalation_agent"
MEMORY_UPDATER_AGENT_NAME: Final[str] = "memory_updater_agent"

# Configuration thresholds - moved from orchestrator for central management
DEFAULT_CLASSIFICATION_THRESHOLD: Final[float] = 70.0
DEFAULT_TICKET_HISTORY_THRESHOLD: Final[float] = 70.0
DEFAULT_RESERVATIONS_THRESHOLD: Final[float] = 70.0
DEFAULT_RESOLUTION_THRESHOLD: Final[float] = 70.0