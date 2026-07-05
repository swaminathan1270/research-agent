from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from graph.state import ResearchState
from agents.search import search_agent
from agents.summarizer import summarizer_agent
from agents.critic import critic_agent
from agents.orchestrator import orchestrator_agent, human_review_node


def route_after_critic(state: ResearchState) -> str:
    """
    Decide what happens after the critic reviews.
    If quality is good enough → go to human review.
    If too low → retry search with a refined approach.
    """
    score = state.get("quality_score", 0)
    error = state.get("error")

    if error:
        return "end_with_error"

    if score >= 6:
        return "human_review"
    else:
        print(f"\n⚠️  Quality score {score}/10 too low. Routing back to search...")
        # Count retries to avoid infinite loops
        retries = state.get("_retry_count", 0)
        if retries >= 2:
            print("   Max retries reached. Proceeding to human review anyway.")
            return "human_review"
        return "retry_search"


def build_graph():
    builder = StateGraph(ResearchState)

    # Add all nodes
    builder.add_node("search", search_agent)
    builder.add_node("summarize", summarizer_agent)
    builder.add_node("critic", critic_agent)
    builder.add_node("human_review", human_review_node)
    builder.add_node("finalize", orchestrator_agent)

    # Entry point
    builder.set_entry_point("search")

    # Linear flow: search → summarize → critic
    builder.add_edge("search", "summarize")
    builder.add_edge("summarize", "critic")

    # Conditional routing after critic
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "human_review": "human_review",
            "retry_search": "search",
            "end_with_error": END,
        },
    )

    # After human review → finalize → end
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)

    # Memory saver persists state between API calls (required for human-in-the-loop)
    memory = MemorySaver()

    return builder.compile(
        checkpointer=memory,
        interrupt_before=["human_review"],  # PAUSE HERE and wait for external resume
    )


# Single graph instance used by the API
graph = build_graph()