from typing import TypedDict, List, Optional, Annotated
import operator


class SearchResult(TypedDict):
    title: str
    url: str
    content: str


class ResearchState(TypedDict):
    # Input
    query: str

    # Accumulated by agents (operator.add merges lists from parallel nodes)
    search_results: Annotated[List[SearchResult], operator.add]
    summaries: Annotated[List[str], operator.add]

    # Set by critic agent
    critique: Optional[str]
    quality_score: Optional[float]

    # Set by human review step
    approval_status: Optional[str]   # "approved" | "rejected" | "pending"
    human_feedback: Optional[str]

    # Final output
    final_report: Optional[str]
    error: Optional[str]