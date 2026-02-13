"""
CultPass Agentic Application Module

This module orchestrates the complete agent workflow for processing CultPass support tickets.
It sets up the state graph, initializes all agents, and provides test executions.
"""

import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph

# 更新导入路径以匹配新的目录结构
from agentic.agents.constants import (
    ARTICLE_FETCHER_AGENT_NAME,
    CLASSIFIER_AGENT_NAME,
    ESCALATION_AGENT_NAME,
    MEMORY_UPDATER_AGENT_NAME,
    ORCHESTRATOR_AGENT_NAME,
    RESERVATION_FETCHER_AGENT_NAME,
    RESOLUTION_AGENT_NAME,
    TICKET_FETCHER_AGENT_NAME,
    DEFAULT_CLASSIFICATION_THRESHOLD,
    DEFAULT_TICKET_HISTORY_THRESHOLD,
    DEFAULT_RESERVATIONS_THRESHOLD,
    DEFAULT_RESOLUTION_THRESHOLD,
)
from agentic.agents.states import AgentState
from agentic.agents.orchestrator import OrchestratorAgent
from agentic.agents.classifier import ClassifierAgent
from agentic.agents.fetchers.ticket_fetcher import TicketFetcherAgent
from agentic.agents.fetchers.reservation_fetcher import ReservationFetcherAgent
from agentic.agents.fetchers.articles_fetcher import ArticlesFetcherAgent
from agentic.agents.resolver import ResolutionAgent
from agentic.agents.escalator import EscalationAgent
from agentic.agents.memory_updater import MemoryUpdaterAgent

# Load environment variables
load_dotenv()

# Constants
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.0
CACHE_DIR_NAME = "cache"
IMAGES_DIR_NAME = "images"
GRAPH_FILENAME = "graph_outline.png"

# Test user IDs
TEST_USER_ID_1 = "888fb2"
TEST_USER_ID_2 = "88382b"

# Test scenarios
TEST_SCENARIOS = [
    {
        "name": "Location Change Request",
        "user_id": TEST_USER_ID_1,
        "ticket_text": (
            "I need to change the location of my subscription as I will be traveling "
            "to a different country next month. How can I update my account settings "
            "to reflect this change?"
        ),
    },
    {
        "name": "Reservation Details Inquiry",
        "user_id": TEST_USER_ID_1,
        "ticket_text": (
            "Can you remind me what my last reservation details were? "
            "I think I booked something for next weekend but can't recall the specifics."
        ),
    },
    {
        "name": "Off-topic Query",
        "user_id": TEST_USER_ID_2,
        "ticket_text": "Yo yo my man, what is the best cupcake recipe??",
    },
    {
        "name": "Reservation Details Repeat",
        "user_id": TEST_USER_ID_1,
        "ticket_text": (
            "Ah, shoot, what was my last reservation again? "
            "I think I booked something for next weekend but can't remember the details."
        ),
    },
]


class AgenticApp:
    """Main application class for the CultPass agentic system."""
    
    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the AgenticApp.
        
        Args:
            cache_dir: Directory for cache and checkpoints. If None, uses default.
            config: Optional configuration dictionary for thresholds.
        """
        self.base_dir = Path(__file__).parent
        self.cache_dir = cache_dir or (self.base_dir / CACHE_DIR_NAME)
        self.images_dir = self.base_dir / IMAGES_DIR_NAME
        self.config = config or {}
        
        self.orchestrator: Optional[OrchestratorAgent] = None
        self.graph: Optional[StateGraph] = None
        self._setup_directories()
    
    def _setup_directories(self) -> None:
        """Create necessary directories for cache and images."""
        # Create images directory if it doesn't exist
        self.images_dir.mkdir(parents=True, exist_ok=True)
        
        # Clean and recreate cache directory
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            print(f"Removed existing cache directory: {self.cache_dir}")
        
        self.cache_dir.mkdir(parents=True)
        print(f"Created cache directory: {self.cache_dir}")
    
    def _create_llm(self) -> ChatOpenAI:
        """
        Create and configure the language model.
        
        Returns:
            Configured ChatOpenAI instance
        """
        # Get configuration from environment
        model_name = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
        temperature = os.getenv("TEMPERATURE", "0")
        api_key = os.getenv("VOCAREUM_API_KEY")
        
        # Validate API key
        if not api_key:
            raise ValueError(
                "VOCAREUM_API_KEY environment variable is not set. "
                "Please check your .env file or environment variables."
            )
        
        # Log configuration (without exposing full API key)
        masked_key = f"{api_key[:8]}...{api_key[-4:]}" if len(api_key) > 12 else "***"
        print(f"✅ Initializing ChatOpenAI with:")
        print(f"   - Model: {model_name}")
        print(f"   - Temperature: {temperature}")
        print(f"   - Base URL: https://openai.vocareum.com/v1")
        print(f"   - API Key: {masked_key}")
        
        # Create and return the LLM instance
        return ChatOpenAI(
            model=model_name,
            temperature=float(temperature),
            base_url="https://openai.vocareum.com/v1",
            api_key=api_key,
        )
    
    def _initialize_agents(self, llm: ChatOpenAI) -> Dict[str, Any]:
        """
        Initialize all agents for the workflow.
        
        Args:
            llm: Language model instance
            
        Returns:
            Dictionary mapping agent names to agent instances
        """
        # Orchestrator agent with configurable thresholds
        self.orchestrator = OrchestratorAgent(
            cache_directory=self.cache_dir,
            classification_threshold=self.config.get(
                "classification_threshold", 
                DEFAULT_CLASSIFICATION_THRESHOLD
            ),
            ticket_history_threshold=self.config.get(
                "ticket_history_threshold",
                DEFAULT_TICKET_HISTORY_THRESHOLD
            ),
            reservations_threshold=self.config.get(
                "reservations_threshold",
                DEFAULT_RESERVATIONS_THRESHOLD
            ),
            resolution_threshold=self.config.get(
                "resolution_threshold",
                DEFAULT_RESOLUTION_THRESHOLD
            ),
        )
        
        # Initialize all other agents with the same LLM
        agents = {
            ORCHESTRATOR_AGENT_NAME: self.orchestrator,
            CLASSIFIER_AGENT_NAME: ClassifierAgent(llm),
            TICKET_FETCHER_AGENT_NAME: TicketFetcherAgent(llm),
            RESERVATION_FETCHER_AGENT_NAME: ReservationFetcherAgent(llm),
            ARTICLE_FETCHER_AGENT_NAME: ArticlesFetcherAgent(llm),
            RESOLUTION_AGENT_NAME: ResolutionAgent(llm),
            ESCALATION_AGENT_NAME: EscalationAgent(llm),
            MEMORY_UPDATER_AGENT_NAME: MemoryUpdaterAgent(llm),
        }
        
        return agents
    
    def build_workflow(self) -> StateGraph:
        """
        Build the complete workflow graph.
        
        Returns:
            Configured StateGraph instance
        """
        # Initialize LLM and agents
        llm = self._create_llm()
        agents = self._initialize_agents(llm)
        
        # Create workflow graph
        workflow = StateGraph(AgentState)
        
        # Add all nodes to the graph
        for agent_name, agent_instance in agents.items():
            workflow.add_node(agent_name, agent_instance)
        
        # Set entry point
        workflow.set_entry_point(ORCHESTRATOR_AGENT_NAME)
        
        self.graph = workflow
        return workflow
    
    def compile_graph(self) -> StateGraph:
        """
        Compile the workflow graph with checkpointing.
        
        Returns:
            Compiled graph ready for execution
        """
        if not self.graph:
            self.build_workflow()
        
        # Use MemorySaver for checkpointing
        checkpointer = MemorySaver()
        compiled_graph = self.graph.compile(checkpointer=checkpointer)
        
        return compiled_graph
    
    def save_graph_visualization(self, graph: StateGraph) -> None:
        """
        Save the graph visualization as a PNG file.
        
        Args:
            graph: Compiled graph instance
        """
        try:
            png_data = graph.get_graph().draw_mermaid_png()
            graph_path = self.images_dir / GRAPH_FILENAME
            graph_path.write_bytes(png_data)
            print(f"✅ Successfully saved graph visualization to: {graph_path}")
        except ImportError:
            print("⚠️ Mermaid visualization requires additional dependencies.")
            print("   Install with: pip install langgraph-viz")
        except Exception as e:
            print(f"⚠️ Failed to save graph visualization: {e}")
    
    def create_test_input(
        self,
        ticket_text: str,
        user_id: str,
        priority: str = "high",
        channel: str = "email",
    ) -> Dict[str, Any]:
        """
        Create a test input dictionary for the workflow.
        
        Args:
            ticket_text: The support ticket content
            user_id: User identifier
            priority: Ticket priority level
            channel: Communication channel
            
        Returns:
            Formatted input dictionary
        """
        return {
            "ticket_text": ticket_text,
            "ticket_metadata": {
                "submission_date": "2024-10-01",
                "priority": priority,
                "channel": channel,
            },
            "account_id": "cultpass",
            "user_id": user_id,
            "user_preference": None,
        }
    
    def run_test_scenarios(self) -> List[Dict[str, Any]]:
        """
        Run predefined test scenarios through the workflow.
        """
        responses = []
        
        for i, scenario in enumerate(TEST_SCENARIOS, 1):
            print(f"\n{'='*60}")
            print(f"Test Scenario {i}: {scenario['name']}")
            print(f"{'='*60}")
            
            # 为每个场景重新编译图
            self.graph = None
            graph = self.compile_graph()
            
            test_input = self.create_test_input(
                ticket_text=scenario["ticket_text"],
                user_id=scenario["user_id"],
            )
            
            try:
                # 增加递归限制
                unique_thread_id = f"{scenario['user_id']}_{i}_{datetime.now().timestamp()}"
                
                response = graph.invoke(
                    test_input,
                    {
                        "configurable": {"thread_id": unique_thread_id},
                        "recursion_limit": 50
                    }
                )
                
                # 显示预订信息（如果存在）
                if "reservation" in scenario["name"].lower():
                    if response.get("reservations"):
                        print(f"✅ Found {len(response['reservations'])} reservations")
                    else:
                        print("⚠️ No reservations found in response")
                
                # ✅ 添加 Resolution 显示
                if response.get("resolution_text"):
                    print(f"\n📝 Resolution: {response['resolution_text'][:200]}...")
                else:
                    print(f"\n⚠️ No resolution text in response")
                
                # 显示升级信息（如果存在）
                if response.get("escalation_reason"):
                    print(f"⚠️ Escalated: {response['escalation_reason'][:100]}...")
                
                responses.append(response)
                print(f"\n✅ Response received")
                
            except Exception as e:
                print(f"❌ Error in scenario {i}: {e}")
                if self.orchestrator:
                    print(f"   State: classification={self.orchestrator._classification_processed}, "
                        f"data_fetching={self.orchestrator._data_fetching_processed}, "
                        f"resolution={self.orchestrator._resolution_attempted}")
                responses.append({"error": str(e)})
            finally:
                if self.orchestrator:
                    self.orchestrator.reset()
        
        return responses

def main():
    """Main entry point for the application."""
    print("🚀 Starting CultPass Agentic Application...")
    print(f"📁 Using refactored agent structure: agentic/agents/")
    print(f"   - Base classes: base.py")
    print(f"   - Fetchers: fetchers/")
    print(f"   - Classifier: classifier.py")
    print(f"   - Resolver: resolver.py")
    print(f"   - Escalator: escalator.py")
    print(f"   - Memory Updater: memory_updater.py")
    
    try:
        # Configuration for thresholds (optional)
        config = {
            "classification_threshold": 70.0,
            "ticket_history_threshold": 70.0,
            "reservations_threshold": 70.0,
            "resolution_threshold": 70.0,
        }
        
        # Initialize and run the application
        app = AgenticApp(config=config)
        responses = app.run_test_scenarios()
        
        print(f"\n{'='*60}")
        print(f"✅ Completed {len(responses)} test scenarios")
        print(f"{'='*60}")
        
        # Summary statistics
        successful = sum(1 for r in responses if "error" not in r)
        print(f"📊 Success rate: {successful}/{len(responses)}")
        
        # Print final status
        print(f"\n✨ Agentic system ready with refactored architecture!")
        
    except Exception as e:
        print(f"❌ Application failed: {e}")
        raise


if __name__ == "__main__":
    main()