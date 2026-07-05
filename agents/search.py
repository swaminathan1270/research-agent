import os
from dotenv import load_dotenv
from tavily import TavilyClient
from graph.state import ResearchState

load_dotenv()

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def search_agent(state: ResearchState) -> dict:
    """Search the web for information about the query."""
    print(f"\n🔍 Search Agent: Searching for '{state['query']}'...")

    try:
        results = client.search(
            query=state["query"],
            max_results=5,
            search_depth="advanced",
            include_raw_content=False,
        )

        search_results = [
            {
                "title": r.get("title", "No title"),
                "url": r.get("url", ""),
                "content": r.get("content", "")[:1500],  # limit content length
            }
            for r in results.get("results", [])
        ]

        print(f"   ✅ Found {len(search_results)} results")
        return {"search_results": search_results}

    except Exception as e:
        print(f"   ❌ Search failed: {e}")
        return {"search_results": [], "error": str(e)}