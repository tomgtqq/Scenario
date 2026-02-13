# utils.py
import os
from typing import List, Optional
from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
from contextlib import contextmanager
from langchain_core.messages import (
    SystemMessage,
    HumanMessage, 
)
from langgraph.graph.state import CompiledStateGraph

import data.models.udahub as udahub


Base = declarative_base()

def reset_db(db_path: str, echo: bool = True):
    """Drops the existing udahub.db file and recreates all tables."""

    # Remove the file if it exists
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"✅ Removed existing {db_path}")

    # Create a new engine and recreate tables
    engine = create_engine(f"sqlite:///{db_path}", echo=echo)
    Base.metadata.create_all(engine)
    print(f"✅ Recreated {db_path} with fresh schema")


@contextmanager
def get_session(engine: Engine):
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except:
        session.rollback()
        raise
    finally:
        session.close()


def model_to_dict(instance):
    """Convert a SQLAlchemy model instance to a dictionary."""
    return {
        column.name: getattr(instance, column.name)
        for column in instance.__table__.columns
    }


def chat_interface(agent: CompiledStateGraph, ticket_id: str):
    is_first_iteration = False
    messages = [SystemMessage(content=f"ThreadId: {ticket_id}")]
    while True:
        user_input = input("User: ")
        print("User:", user_input)
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Assistant: Goodbye!")
            break
        messages = [HumanMessage(content=user_input)]
        if is_first_iteration:
            messages.append(HumanMessage(content=user_input))
        trigger = {
            "messages": messages
        }
        config = {
            "configurable": {
                "thread_id": ticket_id,
            }
        }
        
        result = agent.invoke(input=trigger, config=config)
        print("Assistant:", result["messages"][-1].content)
        is_first_iteration = False


def get_available_tags(account_id: str) -> List[str]:
    """
    Fetch available tags for a given account from the knowledge base.
    
    Args:
        account_id: The account identifier
        
    Returns:
        List of unique tags available for the account
    """
    try:
        from data.models.udahub import UDAHUB_DB
        from sqlalchemy import create_engine, text
        
        engine = create_engine(f"sqlite:///{UDAHUB_DB}", echo=False)
        
        with get_session(engine) as session:
            # Query to get all unique tags for this account
            # Tags are stored as comma-separated strings, so we need to split them
            result = session.execute(
                text("""
                    SELECT DISTINCT TRIM(value) as tag
                    FROM knowledge, json_each('["' || REPLACE(tags, ',', '","') || '"]')
                    WHERE account_id = :account_id
                    AND value != ''
                    ORDER BY tag
                """),
                {"account_id": account_id}
            )
            
            tags = [row[0] for row in result]
            
            # If no tags found or JSON approach fails, fallback to manual parsing
            if not tags:
                from data.models.udahub import Knowledge
                
                knowledge_articles = session.query(Knowledge).filter_by(
                    account_id=account_id
                ).all()
                
                tag_set = set()
                for article in knowledge_articles:
                    if article.tags:
                        # Split by comma and strip whitespace
                        article_tags = [tag.strip() for tag in article.tags.split(',')]
                        tag_set.update(article_tags)
                
                tags = sorted(list(tag_set))
            
            # Default tags if nothing found
            if not tags:
                tags = [
                    "account", "attendance", "booking", "cancelation", 
                    "events", "login", "payment", "reservation", 
                    "subscription", "support", "technical"
                ]
            
            return tags
            
    except Exception as e:
        print(f"Warning: Failed to fetch tags for account {account_id}: {e}")
        # Return default tags as fallback
        return [
            "account", "attendance", "booking", "cancelation", 
            "events", "login", "payment", "reservation", 
            "subscription", "support", "technical"
        ]


# def get_cultpass_tags() -> List[str]:
#     """
#     Get default tags for CultPass account.
    
#     Returns:
#         List of default CultPass tags
#     """
#     return [
#         "account", "attendance", "booking", "cancelation", 
#         "events", "login", "payment", "reservation", 
#         "subscription", "support", "technical",
#         "location", "settings", "travel", "security", "email",
#         "equipment", "rentals", "preparation", "liability",
#         "transfer", "no-show", "guest", "complaint", "venue",
#         "age restriction", "review", "rating", "feedback",
#         "QR code", "scanning", "entry", "international"
#     ]