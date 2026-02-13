"""
State definitions for the agentic system.
"""
from functools import cache
from typing import Dict, List, Literal, Optional, Type

from langgraph.graph.message import MessagesState
from pydantic import BaseModel, Field, create_model

# 移除有问题的导入
# from utils import get_available_tags  # Assuming this exists

# 默认标签，当数据库获取失败时使用
DEFAULT_TAGS = [
    "account", "attendance", "booking", "cancelation", 
    "events", "login", "payment", "reservation", 
    "subscription", "support", "technical",
    "location", "settings", "travel", "security", "email",
    "equipment", "rentals", "preparation", "liability",
    "transfer", "no-show", "guest", "complaint", "venue",
    "age restriction", "review", "rating", "feedback",
    "QR code", "scanning", "entry", "international"
]


@cache
def get_available_tags(account_id: str) -> List[str]:
    """
    Fetch available tags for a given account from the knowledge base.
    
    Args:
        account_id: The account identifier
        
    Returns:
        List of unique tags available for the account
    """
    try:
        # 直接从 tools 模块导入数据库引擎
        from agentic.tools.tools import UDAHUB_ENGINE
        from sqlalchemy import text
        
        with UDAHUB_ENGINE.connect() as conn:
            # 查询该账户下所有文章的标签
            result = conn.execute(
                text("""
                    SELECT tags 
                    FROM knowledge 
                    WHERE account_id = :account_id 
                    AND tags IS NOT NULL 
                    AND tags != ''
                """),
                {"account_id": account_id}
            )
            
            tags_set = set()
            for row in result:
                if row[0]:
                    # 标签以逗号分隔，需要拆分并去除空白
                    article_tags = [tag.strip() for tag in row[0].split(',')]
                    tags_set.update(article_tags)
            
            available_tags = sorted(list(tags_set)) if tags_set else DEFAULT_TAGS
            print(f"✅ Fetched {len(available_tags)} tags for account {account_id}")
            return available_tags
            
    except ImportError:
        print(f"⚠️ Could not import UDAHUB_ENGINE, using default tags")
        return DEFAULT_TAGS
    except Exception as e:
        print(f"⚠️ Failed to fetch tags for account {account_id}: {e}")
        print(f"   Using default tags instead")
        return DEFAULT_TAGS


class AgentState(MessagesState):
    """Main state container for the entire agent workflow."""
    
    # Core ticket information
    ticket_text: str
    ticket_metadata: Dict[str, str]
    account_id: str
    user_id: str
    user_preference: Optional[str] = None

    # Classification results
    tags: List[str] = []
    classification_score: float = -1.0
    needs_ticket_history_score: float = -1.0
    needs_reservations_score: float = -1.0

    # Fetched data
    previous_tickets: List[Dict[str, str]] = []
    reservations: List[Dict[str, str]] = []
    relevant_articles: List[Dict[str, str]] = []

    # Resolution results
    resolution_text: Optional[str] = None
    resolution_score: float = -1.0

    # Escalation results
    escalation_reason: Optional[str] = None
    urgency_level: Optional[str] = None

    # Memory updates
    should_update_preference: bool = False
    new_preference: Optional[str] = None


@cache
def create_classifier_schema(account_id: str) -> Type[BaseModel]:
    """
    Dynamically create classifier schema based on account-specific tags.
    
    Args:
        account_id: The account identifier for fetching available tags
        
    Returns:
        A Pydantic model class with dynamically generated Literal fields
    """
    # 获取可用标签，如果失败则使用默认标签
    available_tags: List[str] = get_available_tags(account_id)
    
    # 确保至少有一个标签
    if not available_tags:
        available_tags = ["general"]
    
    # 限制标签数量，避免 Literal 类型过长
    if len(available_tags) > 50:
        available_tags = available_tags[:50]
        print(f"⚠️ Truncated tags to 50 for account {account_id}")
    
    TagLiteral = Literal[tuple(available_tags)]
    
    fields = {
        "classification_score": (
            float,
            Field(
                description="Confidence score (0-100) for ticket classification clarity.",
                ge=0,
                le=100
            )
        ),
        "needs_ticket_history_score": (
            float,
            Field(
                description="Confidence score (0-100) that historical ticket data is needed.",
                ge=0,
                le=100
            )
        ),
        "needs_reservations_score": (
            float,
            Field(
                description="Confidence score (0-100) that reservation data is needed.",
                ge=0,
                le=100
            )
        ),
        "tags": (
            List[TagLiteral],
            Field(
                description=f"Relevant tags from available list: {', '.join(available_tags[:10])}...",
                min_items=1
            )
        )
    }
    
    return create_model(
        f"ClassifierSchema_{account_id}",
        **fields,
        __doc__="Dynamic classification schema with account-specific tags."
    )


# ============ Pydantic Models for Structured Outputs ============

class Article(BaseModel):
    """Knowledge base article model."""
    
    title: str = Field(description="Article title")
    content: str = Field(description="Full article content")
    tags: str = Field(description="Comma-separated article tags")


class ArticleFetcherResult(BaseModel):
    """Structured response for article fetching."""
    
    relevant_articles: List[Article] = Field(
        description="List of relevant knowledge articles",
        min_items=1
    )


class Reservation(BaseModel):
    """User reservation model."""
    
    details: str = Field(description="Event name, date, and location")
    status: str = Field(description="Reservation status (confirmed, cancelled, etc.)")
    metadata: str = Field(description="Additional reservation metadata", alias="other")


class ReservationFetcherResult(BaseModel):
    """Structured response for reservation fetching."""
    
    reservations: List[Reservation] = Field(
        description="List of user reservations",
        min_items=0
    )


class Ticket(BaseModel):
    """Previous ticket model."""
    
    content: str = Field(description="Full ticket content")
    tags: str = Field(description="Ticket tags")
    metadata: str = Field(description="Additional ticket metadata", alias="other")


class TicketFetcherResult(BaseModel):
    """Structured response for ticket fetching."""
    
    previous_tickets: List[Ticket] = Field(
        description="List of previous user tickets",
        min_items=0
    )


class ResolutionResult(BaseModel):
    """Resolution generation result."""
    
    resolution_text: str = Field(description="Comprehensive resolution response")
    resolution_score: float = Field(
        description="Resolution quality score (0-100)",
        ge=0,
        le=100
    )


class EscalationResult(BaseModel):
    """Escalation decision result."""
    
    escalation_reason: str = Field(description="Detailed justification for escalation")
    urgency_level: Literal["low", "medium", "high", "critical"] = Field(
        description="Escalation priority level"
    )


class MemoryUpdate(BaseModel):
    """Long-term memory update result."""
    
    should_update: bool = Field(description="Whether to persist new information")
    new_preference: Optional[str] = Field(
        None,
        description="User preference extracted from interaction"
    )
    resolution_summary: Optional[str] = Field(
        None,
        description="One-sentence issue summary"
    )