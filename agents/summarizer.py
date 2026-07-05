import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import ResearchState

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY"),
)

SYSTEM_PROMPT = """You are an expert research summarizer. 
Your job is to read web search results and extract the most important, 
accurate information. Always cite your sources with the URL in [brackets]."""

USER_PROMPT_TEMPLATE = """Research query: {query}

Search results:
{results}

Extract 6-8 key findings from these results. Format each as:
- [Finding] — Source: [URL]

Focus on facts, data, and concrete information. Be specific."""


def summarizer_agent(state: ResearchState) -> dict:
    """Summarize search results into key findings with citations."""
    print("\n📝 Summarizer Agent: Extracting key findings...")

    if not state.get("search_results"):
        return {"summaries": ["No search results available to summarize."]}

    # Format search results for the prompt
    results_text = "\n\n---\n\n".join(
        [
            f"Title: {r['title']}\nURL: {r['url']}\nContent: {r['content']}"
            for r in state["search_results"]
        ]
    )

    prompt = USER_PROMPT_TEMPLATE.format(
        query=state["query"],
        results=results_text,
    )

    try:
        response = llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )

        summary = response.content
        print(f"   ✅ Generated summary ({len(summary)} chars)")
        return {"summaries": [summary]}

    except Exception as e:
        print(f"   ❌ Summarization failed: {e}")
        return {"summaries": [], "error": str(e)}