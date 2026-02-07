"""
Web search tool using DuckDuckGo
"""
from langchain.tools import tool
from duckduckgo_search import DDGS


@tool
def web_search(query: str) -> str:
    """
    Search the web for information using DuckDuckGo.
    
    Args:
        query: The search query string
        
    Returns:
        A formatted string with search results
    """
    try:
        # Initialize DuckDuckGo search (no API key needed!)
        ddgs = DDGS()
        
        # Perform search - get top 5 results
        results_raw = ddgs.text(query, max_results=5)
        
        if not results_raw:
            return "No results found"
        
        # Format results
        results = []
        for idx, result in enumerate(results_raw, 1):
            title = result.get("title", "No title")
            body = result.get("body", "No content")
            url = result.get("href", "")
            
            results.append(f"{idx}. {title}\n   {body}\n   Source: {url}\n")
        
        return "\n".join(results)
    
    except Exception as e:
        return f"Error performing web search: {str(e)}"
