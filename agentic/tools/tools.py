"""
Tool functions for fetching data from databases.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

from sqlalchemy import create_engine, or_
from sqlalchemy.orm import joinedload, selectinload
from langchain_core.tools import tool

import data.models.cultpass as cultpass
import data.models.udahub as udahub
from utils import get_session

logger = logging.getLogger(__name__)

# ============ 数据库路径配置 ============
BASE_DIR = Path(__file__).parent.parent.parent

# UDAHUB 数据库
UDAHUB_DB_PATH = BASE_DIR / "data" / "core" / "udahub.db"
CULTPASS_DB_PATH = BASE_DIR / "data" / "external" / "cultpass.db"

# 创建引擎
UDAHUB_ENGINE = create_engine(
    f"sqlite:///{UDAHUB_DB_PATH}",
    echo=False,
    future=True
)

CULTPASS_ENGINE = create_engine(
    f"sqlite:///{CULTPASS_DB_PATH}",
    echo=False,
    future=True
)

logger.info(f"✅ UDAHUB database: {UDAHUB_DB_PATH}")
logger.info(f"✅ CULTPASS database: {CULTPASS_DB_PATH}")


@tool
def fetch_articles(
    account_id: str,
    tags: Optional[List[str]] = None
) -> List[Dict[str, str]]:
    """Fetch relevant knowledge articles based on tags."""
    if not account_id:
        logger.warning("fetch_articles called with empty account_id")
        return []

    try:
        with get_session(UDAHUB_ENGINE) as session:
            query = session.query(udahub.Knowledge).filter_by(
                account_id=account_id
            )

            if tags and isinstance(tags, list):
                tag_filters = []
                for tag in tags:
                    if tag and isinstance(tag, str):
                        tag_filters.append(
                            udahub.Knowledge.tags.like(f"%{tag}%")
                        )
                
                if tag_filters:
                    query = query.filter(or_(*tag_filters))

            articles = query.all()
            logger.debug(f"Fetched {len(articles)} articles for account {account_id}")

            return [
                {
                    "title": article.title or "",
                    "content": article.content or "",
                    "tags": article.tags or "",
                }
                for article in articles
            ]

    except Exception as e:
        logger.error(f"Error fetching articles for account {account_id}: {e}")
        return []


@tool
def fetch_reservations(user_id: str) -> List[Dict[str, Optional[str]]]:
    """
    Fetch reservations for a specific user from CultPass database.
    
    Args:
        user_id: The user identifier.
    
    Returns:
        List of reservations with experience details.
    """
    if not user_id:
        logger.warning("fetch_reservations called with empty user_id")
        return []

    try:
        with get_session(CULTPASS_ENGINE) as session:
            # 检查 Reservation 模型是否存在
            if not hasattr(cultpass, 'Reservation'):
                logger.error("Reservation model not found in cultpass module")
                return []
            
            # 查询用户的预订，关联体验数据
            query = (
                session.query(cultpass.Reservation)
                .options(joinedload(cultpass.Reservation.experience))
                .filter(cultpass.Reservation.user_id == user_id)
                .order_by(cultpass.Reservation.created_at.desc())
            )

            reservations = query.all()
            logger.debug(f"Fetched {len(reservations)} reservations for user {user_id}")

            reservation_list = []
            for reservation in reservations:
                experience = reservation.experience
                
                # 基础预订数据
                reservation_data = {
                    "reservation_id": getattr(reservation, 'reservation_id', ''),
                    "status": getattr(reservation, 'status', 'unknown'),
                    "created_at": (
                        reservation.created_at.isoformat()
                        if hasattr(reservation, 'created_at') and reservation.created_at else None
                    ),
                }

                # 添加体验数据
                if experience:
                    experience_data = {
                        "experience_title": getattr(experience, 'title', ''),
                        "experience_description": getattr(experience, 'description', ''),
                        "experience_location": getattr(experience, 'location', ''),
                        "experience_when": (
                            experience.when.isoformat()
                            if hasattr(experience, 'when') and experience.when else None
                        ),
                        "experience_is_premium": getattr(experience, 'is_premium', False),
                        "experience_slots_available": getattr(experience, 'slots_available', 0),
                    }
                    reservation_data.update(experience_data)

                reservation_list.append(reservation_data)

            return reservation_list

    except Exception as e:
        logger.error(f"Error fetching reservations for user {user_id}: {e}")
        return []


@tool
def fetch_tickets(user_id: str) -> List[Dict]:
    """
    Fetch support tickets for a specific user from UDAHUB database.
    
    Args:
        user_id: The user identifier (external_user_id).
    
    Returns:
        List of tickets with metadata and messages.
    """
    if not user_id:
        logger.warning("fetch_tickets called with empty user_id")
        return []

    try:
        with get_session(UDAHUB_ENGINE) as session:
            # 首先通过 external_user_id 找到对应的内部 user_id
            user = session.query(udahub.User).filter_by(
                external_user_id=user_id
            ).first()
            
            if not user:
                logger.debug(f"No user found with external_user_id: {user_id}")
                return []
            
            # 查询该用户的工单
            query = (
                session.query(udahub.Ticket)
                .options(
                    joinedload(udahub.Ticket.ticket_metadata),
                    selectinload(udahub.Ticket.messages)
                )
                .filter(udahub.Ticket.user_id == user.user_id)
                .order_by(udahub.Ticket.created_at.desc())
            )

            tickets = query.all()
            logger.debug(f"Fetched {len(tickets)} tickets for user {user_id}")

            results = []
            for ticket in tickets:
                # 处理元数据
                metadata = None
                if hasattr(ticket, 'ticket_metadata') and ticket.ticket_metadata:
                    metadata = {
                        "status": getattr(ticket.ticket_metadata, 'status', 'unknown'),
                        "issue_type": getattr(ticket.ticket_metadata, 'main_issue_type', 'general'),
                        "tags": getattr(ticket.ticket_metadata, 'tags', ''),
                    }

                # 处理消息
                messages = []
                if hasattr(ticket, 'messages') and ticket.messages:
                    for msg in ticket.messages:
                        try:
                            role = None
                            if hasattr(msg, 'role'):
                                role = msg.role.value if hasattr(msg.role, 'value') else str(msg.role)
                            
                            messages.append({
                                "role": role,
                                "content": getattr(msg, 'content', ''),
                                "sent_at": (
                                    msg.created_at.isoformat()
                                    if hasattr(msg, 'created_at') and msg.created_at else None
                                ),
                            })
                        except Exception as e:
                            logger.warning(f"Skipping message with invalid data: {e}")
                            continue

                results.append({
                    "ticket_id": getattr(ticket, 'ticket_id', ''),
                    "channel": getattr(ticket, 'channel', 'unknown'),
                    "created_at": (
                        ticket.created_at.isoformat()
                        if hasattr(ticket, 'created_at') and ticket.created_at else None
                    ),
                    "metadata": metadata,
                    "messages": messages,
                })

            return results

    except Exception as e:
        logger.error(f"Error fetching tickets for user {user_id}: {e}")
        return []


def verify_database_connections() -> Dict[str, bool]:
    """Verify that both database connections are working."""
    status = {}
    
    # Test UDAHUB connection
    try:
        with get_session(UDAHUB_ENGINE) as session:
            session.execute("SELECT 1")
            status['udahub'] = True
    except Exception as e:
        logger.error(f"UDAHUB connection failed: {e}")
        status['udahub'] = False
    
    # Test CULTPASS connection
    try:
        with get_session(CULTPASS_ENGINE) as session:
            session.execute("SELECT 1")
            status['cultpass'] = True
    except Exception as e:
        logger.error(f"CULTPASS connection failed: {e}")
        status['cultpass'] = False
    
    return status


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.INFO)
    
    print("🔍 Testing database connections...")
    db_status = verify_database_connections()
    print(f"Database status: {db_status}")
    
    if db_status.get('udahub'):
        print("\n📚 Testing fetch_articles...")
        articles = fetch_articles.func("cultpass", ["subscription"])
        print(f"Fetched {len(articles)} articles")
    
    if db_status.get('cultpass'):
        print("\n🎫 Testing fetch_reservations...")
        reservations = fetch_reservations.func("888fb2")
        print(f"Fetched {len(reservations)} reservations")
    
    print("\n📋 Testing fetch_tickets...")
    tickets = fetch_tickets.func("888fb2")
    print(f"Fetched {len(tickets)} tickets")