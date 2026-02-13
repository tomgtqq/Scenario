"""
Articles fetching agent implementation.
"""
from typing import Any, Dict

from agentic.agents.constants import ARTICLE_FETCHER_AGENT_NAME
from agentic.agents.fetchers.base_fetcher import BaseFetcherAgent
from agentic.agents.states import AgentState, Article, ArticleFetcherResult
from agentic.tools.tools import fetch_articles


class ArticlesFetcherAgent(BaseFetcherAgent):
    """
    Agent responsible for fetching relevant knowledge base articles.
    
    Uses ticket tags and content to retrieve the most helpful FAQ articles
    for resolving the user's issue.
    """
    
    SYSTEM_PROMPT = """
    You are a knowledge base specialist for Account: {account_id}.
    
    OBJECTIVES:
    1. Use the fetch_articles tool to retrieve articles matching the provided tags
    2. If no articles are found OR tags are empty, search all articles and select 
       the single most relevant article based on ticket content
    3. Return ONLY the article dictionaries with title, content, and tags
    
    QUALITY GUIDELINES:
    - Prioritize articles that directly address the user's issue
    - When selecting a single article, ensure it's the most specific and helpful
    - Never return empty results - if no good match exists, explain in response
    """
    
    USER_PROMPT = """
    Ticket text:
    {ticket_text}
    
    Associated tags:
    {tags}
    
    Fetch the most relevant knowledge base articles that can help resolve this ticket.
    """
    
    def __init__(self, llm):
        super().__init__(
            llm=llm,
            tools=[fetch_articles],
            response_format=ArticleFetcherResult,
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=self.USER_PROMPT
        )
    
    def _prepare_invoke_params(self, state: AgentState) -> Dict[str, Any]:
        """Prepare parameters for article fetching."""
        return {
            "account_id": state["account_id"],
            "tags": state.get("tags", []),
            "ticket_text": state["ticket_text"]
        }
    
    def _process_results(self, structured_response: ArticleFetcherResult) -> Dict[str, Any]:
        """Process article results into state updates."""
        articles = [
            {
                'title': article.title,
                'content': article.content,
                'tags': article.tags,
            }
            for article in structured_response.relevant_articles
        ]
        
        return {
            "relevant_articles": articles
        }