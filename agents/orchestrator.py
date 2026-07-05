import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import ResearchState

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    groq_api_key=os.getenv("GROQ_API_KEY"),
)
REPORT_SYSTEM_PROMPT = """You are an expert research writer. 
Write comprehensive, well-structured research reports based on summarized findings.
Use clear headings, include all citations, and make it readable for a general audience."""

REPORT_USER_TEMPLATE = """Write a comprehensive research report on:

**Topic:** {query}

**Research Findings:**
{summaries}

**Quality Review:**
{critique}

**Human Feedback (if any):**
{feedback}

Format the report with:
# [Title]
## Executive Summary
## Key Findings  
## Detailed Analysis
## Sources
## Conclusion

Make it thorough, accurate, and well-cited. Include all source URLs in the Sources section."""


def human_review_node(state: ResearchState) -> dict:
    """
    This node pauses the graph and waits for human approval.
    LangGraph's interrupt_before mechanism handles the actual pause.
    This function just logs the current state for review.
    """
    print("\n⏸️  Human Review: Graph paused for approval")
    print(f"   Quality Score: {state.get('quality_score', 'N/A')}/10")
    print(f"   Critique: {state.get('critique', 'None')[:100]}...")
    print("   Waiting for /approve API call...")

    # Return the current approval status (will be updated externally)
    return {"approval_status": state.get("approval_status", "pending")}


def orchestrator_agent(state: ResearchState) -> dict:
    """Assemble the final research report from all agent outputs."""
    print("\n📊 Orchestrator: Assembling final report...")

    # Check if approved
    if state.get("approval_status") == "rejected":
        return {
            "final_report": "Research rejected by reviewer. Please submit a new query.",
            "error": "Rejected by human reviewer.",
        }

    summaries = "\n\n".join(state.get("summaries", []))
    critique = state.get("critique", "No critique available.")
    feedback = state.get("human_feedback", "No additional feedback.")

    prompt = REPORT_USER_TEMPLATE.format(
        query=state["query"],
        summaries=summaries,
        critique=critique,
        feedback=feedback,
    )

    try:
        response = llm.invoke(
            [SystemMessage(content=REPORT_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )

        report = response.content
        print(f"   ✅ Report generated ({len(report)} chars)")
        return {"final_report": report}

    except Exception as e:
        print(f"   ❌ Report generation failed: {e}")
        return {"final_report": None, "error": str(e)}