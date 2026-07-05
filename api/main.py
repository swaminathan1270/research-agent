import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from graph.graph import graph
from graph.state import ResearchState
from api.models import ResearchRequest, ApprovalRequest, ResearchResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Research Agent API starting up...")
    yield
    print("👋 Research Agent API shutting down...")


app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="AI agents that research any topic and produce cited reports.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/app")
async def serve_frontend():
    return FileResponse("index.html")

# Allow requests from any origin (for frontend development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "message": "Multi-Agent Research Assistant API",
        "docs": "/docs",
        "endpoints": [
            "POST /research — Start a new research job",
            "POST /research/{thread_id}/approve — Approve or reject",
            "GET /research/{thread_id} — Check job status",
        ],
    }


@app.post("/research", response_model=ResearchResponse)
async def start_research(req: ResearchRequest):
    """
    Start a new research job.
    Returns thread_id to use for approval and status checks.
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n{'='*50}")
    print(f"New research job: {thread_id}")
    print(f"Query: {req.query}")
    print(f"{'='*50}")

    initial_state: ResearchState = {
        "query": req.query,
        "search_results": [],
        "summaries": [],
        "critique": None,
        "quality_score": None,
        "approval_status": "pending",
        "human_feedback": None,
        "final_report": None,
        "error": None,
    }

    try:
        # Run the graph — it will pause at human_review node
        graph.invoke(initial_state, config)

        # Read state after pause
        state_snapshot = graph.get_state(config)
        values = state_snapshot.values
        is_paused = bool(state_snapshot.next)

        return ResearchResponse(
            thread_id=thread_id,
            status="awaiting_approval" if is_paused else "complete",
            query=req.query,
            quality_score=values.get("quality_score"),
            critique=values.get("critique"),
            summaries=values.get("summaries", []),
            final_report=values.get("final_report"),
            error=values.get("error"),
            message="Research complete. Review the summary and approve or reject."
            if is_paused
            else "Research finalized.",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Research failed: {str(e)}")


@app.post("/research/{thread_id}/approve", response_model=ResearchResponse)
async def approve_research(thread_id: str, req: ApprovalRequest):
    """
    Approve or reject the research. 
    If approved, the orchestrator generates the final report.
    """
    config = {"configurable": {"thread_id": thread_id}}

    # Check the job exists
    state_snapshot = graph.get_state(config)
    if not state_snapshot or not state_snapshot.values:
        raise HTTPException(status_code=404, detail="Research job not found")

    print(f"\n{'='*50}")
    print(f"Approval received for: {thread_id}")
    print(f"Decision: {req.decision}")
    if req.feedback:
        print(f"Feedback: {req.feedback}")
    print(f"{'='*50}")

    # Update state with human decision
    graph.update_state(
        config,
        {
            "approval_status": req.decision,
            "human_feedback": req.feedback or "No feedback provided.",
        },
    )

    # Resume the graph — it will run the finalize node
    result = graph.invoke(None, config)

    return ResearchResponse(
        thread_id=thread_id,
        status="complete",
        query=result.get("query"),
        quality_score=result.get("quality_score"),
        final_report=result.get("final_report"),
        error=result.get("error"),
        message=f"Research {req.decision}. Final report generated."
        if req.decision == "approved"
        else "Research rejected.",
    )


@app.get("/research/{thread_id}", response_model=ResearchResponse)
async def get_research_status(thread_id: str):
    """Check the current status of a research job."""
    config = {"configurable": {"thread_id": thread_id}}
    state_snapshot = graph.get_state(config)

    if not state_snapshot or not state_snapshot.values:
        raise HTTPException(status_code=404, detail="Research job not found")

    values = state_snapshot.values
    is_paused = bool(state_snapshot.next)

    return ResearchResponse(
        thread_id=thread_id,
        status="awaiting_approval" if is_paused else "complete",
        query=values.get("query"),
        quality_score=values.get("quality_score"),
        critique=values.get("critique"),
        summaries=values.get("summaries", []),
        final_report=values.get("final_report"),
        error=values.get("error"),
    )