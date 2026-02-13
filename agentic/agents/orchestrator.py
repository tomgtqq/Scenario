"""
Orchestrator agent implementation - simplified workflow controller.

This module contains the main orchestrator that coordinates the entire ticket
processing workflow, making routing decisions based on state and thresholds.
"""

import shelve
from pathlib import Path
from typing import Literal, Optional, Union

from langgraph.types import Command

from agentic.agents.constants import (
    ORCHESTRATOR_AGENT_NAME,
    CLASSIFIER_AGENT_NAME,
    TICKET_FETCHER_AGENT_NAME,
    RESERVATION_FETCHER_AGENT_NAME,
    ARTICLE_FETCHER_AGENT_NAME,
    RESOLUTION_AGENT_NAME,
    ESCALATION_AGENT_NAME,
    MEMORY_UPDATER_AGENT_NAME,
    DEFAULT_CLASSIFICATION_THRESHOLD,
    DEFAULT_TICKET_HISTORY_THRESHOLD,
    DEFAULT_RESERVATIONS_THRESHOLD,
    DEFAULT_RESOLUTION_THRESHOLD,
)
from agentic.agents.states import AgentState
from agentic.agents.base import CommandBuilder


class OrchestratorAgent:
    """
    Workflow orchestrator for the agentic ticket processing system.
    
    This agent acts as the central controller, making routing decisions
    based on the current state and configured thresholds.
    
    Responsibilities:
    1. Load user preferences from cache at workflow start
    2. Determine the next agent based on state and thresholds
    3. Handle conditional branching (data fetching, escalation)
    4. Persist memory updates after ticket resolution
    5. Reset workflow state for new tickets
    """
    
    # End of workflow marker
    END = "end"
    
    # Possible next agent types for type hints
    NextAgent = Literal[
        CLASSIFIER_AGENT_NAME,
        TICKET_FETCHER_AGENT_NAME,
        RESERVATION_FETCHER_AGENT_NAME,
        ARTICLE_FETCHER_AGENT_NAME,
        RESOLUTION_AGENT_NAME,
        ESCALATION_AGENT_NAME,
        MEMORY_UPDATER_AGENT_NAME,
        END,  # Now END is defined
    ]
    
    def __init__(
        self,
        classification_threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
        ticket_history_threshold: float = DEFAULT_TICKET_HISTORY_THRESHOLD,
        reservations_threshold: float = DEFAULT_RESERVATIONS_THRESHOLD,
        resolution_threshold: float = DEFAULT_RESOLUTION_THRESHOLD,
        cache_directory: Union[str, Path] = "cache_directory",
    ):
        """
        Initialize the orchestrator with configurable thresholds.
        
        Args:
            classification_threshold: Minimum score to consider classification successful
            ticket_history_threshold: Minimum score to trigger ticket history fetching
            reservations_threshold: Minimum score to trigger reservation fetching
            resolution_threshold: Minimum score to consider resolution successful
            cache_directory: Directory for shelve cache storage
        """
        self.classification_threshold = classification_threshold
        self.ticket_history_threshold = ticket_history_threshold
        self.reservations_threshold = reservations_threshold
        self.resolution_threshold = resolution_threshold
        
        # Setup cache path
        self.cache_path = Path(cache_directory) / "user_preferences.db"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Track workflow state
        self._classification_processed = False
        self._data_fetching_processed = False
        self._resolution_attempted = False
        
    def __call__(self, state: AgentState) -> Command:
        """Determine the next agent to execute based on current state."""
        
        from langgraph.graph import END  # 导入 LangGraph 的 END
        
        # Step 1: Load user preferences from cache (first time only)
        if not self._classification_processed:
            return self._load_user_preferences(state)
        
        # Step 2: Route based on where we are in the workflow
        next_agent = self._determine_next_agent(state)
        
        # 🔧 修复：使用 LangGraph 的 END，而不是字符串
        if next_agent == self.END:
            return Command(
                goto=END,  # 使用导入的 END
                update={}
            )
        
        # Build command with optional updates
        updates = self._build_state_updates(state, next_agent)
        
        return Command(
            goto=next_agent,
            update=updates
        )
    
    def _load_user_preferences(self, state: AgentState) -> Command:
        """
        Load user preferences from shelve cache.
        
        Args:
            state: Current agent state
            
        Returns:
            Command to classifier agent with loaded preferences
        """
        user_id = state.get("user_id")
        user_preference = None
        
        if user_id:
            try:
                with shelve.open(str(self.cache_path)) as cache:
                    user_preference = cache.get(user_id)
            except Exception as e:
                print(f"Warning: Failed to load user preferences from cache: {e}")
        
        self._classification_processed = True
        
        return CommandBuilder.create_update_command(
            goto=CLASSIFIER_AGENT_NAME,
            user_preference=user_preference
        )
    
    def _determine_next_agent(self, state: AgentState) -> NextAgent:
        """
        Determine the next agent based on current state and thresholds.
        """
        # 检查是否应该结束工作流
        if self._should_end_workflow(state):
            return self.END
        
        # Step 1: 分类阶段 - 确保只执行一次
        if not self._classification_processed:
            # 这不应该发生，因为 __call__ 中已经处理
            return CLASSIFIER_AGENT_NAME
        
        # Step 2: 数据获取阶段
        if not self._data_fetching_processed:
            # 检查是否需要获取历史工单
            needs_tickets = state.get(
                "needs_ticket_history_score", 0.0
            ) >= self.ticket_history_threshold
            
            if needs_tickets and not state.get("previous_tickets"):
                return TICKET_FETCHER_AGENT_NAME
            
            # 检查是否需要获取预订
            needs_reservations = state.get(
                "needs_reservations_score", 0.0
            ) >= self.reservations_threshold
            
            if needs_reservations and not state.get("reservations"):
                return RESERVATION_FETCHER_AGENT_NAME
            
            # 数据获取完成，标记为已处理
            self._data_fetching_processed = True
            return ARTICLE_FETCHER_AGENT_NAME
        
        # Step 3: 文章获取阶段
        if not state.get("relevant_articles"):
            return ARTICLE_FETCHER_AGENT_NAME
        
        # Step 4: 决议生成阶段 - 确保只执行一次
        if not self._resolution_attempted:
            self._resolution_attempted = True
            return RESOLUTION_AGENT_NAME
        
        # Step 5: 决议评估阶段
        resolution_score = state.get("resolution_score", -1.0)
        
        # 如果决议分数低于阈值，升级
        if resolution_score < self.resolution_threshold:
            # 确保只升级一次
            if not state.get("escalation_reason"):
                return ESCALATION_AGENT_NAME
        
        # Step 6: 内存更新和结束
        if not state.get("should_update_preference"):
            return MEMORY_UPDATER_AGENT_NAME
        
        return self.END
    
    def _determine_data_fetching_needs(self, state: AgentState) -> NextAgent:
        """
        Determine which data fetching agents are needed based on classification.
        
        Args:
            state: Agent state with classification scores
            
        Returns:
            Next agent to execute (ticket fetcher, reservation fetcher, or articles fetcher)
        """
        needs_ticket_history = state.get(
            "needs_ticket_history_score", 0.0
        ) >= self.ticket_history_threshold
        
        needs_reservations = state.get(
            "needs_reservations_score", 0.0
        ) >= self.reservations_threshold
        
        # Priority: Ticket history > Reservations > Articles
        if needs_ticket_history and not state.get("previous_tickets"):
            return TICKET_FETCHER_AGENT_NAME
        
        if needs_reservations and not state.get("reservations"):
            return RESERVATION_FETCHER_AGENT_NAME
        
        self._data_fetching_processed = True
        return ARTICLE_FETCHER_AGENT_NAME
    
    def _should_end_workflow(self, state: AgentState) -> bool:
        """
        Check if the workflow should end.
        
        Args:
            state: Current agent state
            
        Returns:
            True if workflow should end, False otherwise
        """
        # End after memory update
        if state.get("should_update_preference") is not None:
            return True
        
        # End if already escalated and processed
        if state.get("escalation_reason") and self._resolution_attempted:
            return True
        
        return False
    
    def _build_state_updates(
        self,
        state: AgentState,
        next_agent: NextAgent
    ) -> dict:
        """
        Build state updates based on the current state and next agent.
        
        Args:
            state: Current agent state
            next_agent: Next agent to execute
            
        Returns:
            Dictionary of state updates
        """
        updates = {}
        
        # Track resolution attempt
        if next_agent == RESOLUTION_AGENT_NAME:
            self._resolution_attempted = True
        
        # Handle memory persistence when ending
        if next_agent == self.END and state.get("should_update_preference"):
            self._persist_user_preference(state)
        
        return updates
    
    def _persist_user_preference(self, state: AgentState) -> None:
        """
        Persist user preference to shelve cache.
        
        Args:
            state: Current agent state with preference updates
        """
        user_id = state.get("user_id")
        new_preference = state.get("new_preference")
        
        if user_id and new_preference:
            try:
                with shelve.open(str(self.cache_path)) as cache:
                    cache[user_id] = new_preference
                print(f"✅ Persisted user preference for {user_id}")
            except Exception as e:
                print(f"Warning: Failed to persist user preference: {e}")
    
    def reset(self) -> None:
        """Reset the orchestrator's internal state for a new ticket."""
        self._classification_processed = False
        self._data_fetching_processed = False
        self._resolution_attempted = False
    
    def get_next_agent(self, state: AgentState) -> str:
        """
        Public method for LangGraph to get the next agent.
        
        This method is called by LangGraph's conditional edges.
        
        Args:
            state: Current agent state
            
        Returns:
            Name of the next agent or END
        """
        next_agent = self._determine_next_agent(state)
        return self.END if next_agent == self.END else next_agent
    
    def should_fetch_tickets(self, state: AgentState) -> bool:
        """
        Determine if ticket history should be fetched.
        
        Args:
            state: Current agent state
            
        Returns:
            True if ticket fetcher should be called
        """
        needs_tickets = state.get(
            "needs_ticket_history_score", 0.0
        ) >= self.ticket_history_threshold
        
        return (
            needs_tickets and
            not state.get("previous_tickets") and
            self._classification_processed and
            not self._data_fetching_processed
        )
    
    def should_fetch_reservations(self, state: AgentState) -> bool:
        """
        Determine if reservations should be fetched.
        
        Args:
            state: Current agent state
            
        Returns:
            True if reservation fetcher should be called
        """
        needs_reservations = state.get(
            "needs_reservations_score", 0.0
        ) >= self.reservations_threshold
        
        return (
            needs_reservations and
            not state.get("reservations") and
            self._classification_processed and
            not self._data_fetching_processed
        )
    
    def should_escalate(self, state: AgentState) -> bool:
        """
        Determine if ticket should be escalated.
        
        Args:
            state: Current agent state
            
        Returns:
            True if escalation is needed
        """
        resolution_score = state.get("resolution_score", -1.0)
        
        return (
            self._resolution_attempted and
            resolution_score < self.resolution_threshold and
            not state.get("escalation_reason")
        )
    
    def should_update_memory(self, state: AgentState) -> bool:
        """
        Determine if memory should be updated.
        
        Args:
            state: Current agent state
            
        Returns:
            True if memory updater should be called
        """
        return (
            self._resolution_attempted and
            not state.get("should_update_preference") and
            not state.get("escalation_reason")
        )
    
    def get_cache_stats(self) -> dict:
        """
        Get statistics about the user preference cache.
        
        Returns:
            Dictionary with cache statistics
        """
        try:
            with shelve.open(str(self.cache_path)) as cache:
                return {
                    "cache_path": str(self.cache_path),
                    "cache_size": len(cache),
                    "cache_keys": list(cache.keys()),
                }
        except Exception as e:
            return {
                "cache_path": str(self.cache_path),
                "error": str(e),
            }
    
    def clear_cache(self) -> None:
        """Clear all user preferences from cache."""
        try:
            with shelve.open(str(self.cache_path)) as cache:
                cache.clear()
            print("✅ Cache cleared successfully")
        except Exception as e:
            print(f"Warning: Failed to clear cache: {e}")


# 为了向后兼容，保留原类名别名
Orchestrator = OrchestratorAgent