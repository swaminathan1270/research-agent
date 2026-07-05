import os
import json
import re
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
SYSTEM_PROMPT = """You are a critical research reviewer. 
Evaluate research summaries for quality, accuracy, and completeness.
Always respond with valid JSON only — no markdown, no explanation outside the JSON."""

USER_PROMPT_TEMPLATE = """Review this research summary and score it.

Original query: {query}

Summary to review:
{summary}

Respond with ONLY this JSON structure (no markdown code blocks):
{{
  "score": <integer 1-10>,
  "strengths": ["<strength 1>", "<strength 2>"],
  "issues": ["<issue 1>", "<issue 2>"],
  "missing_topics": ["<topic that should be covered>"],
  "verdict": "<pass or fail>",
  "reasoning": "<one sentence explaining verdict>"
}}

Score guide: 1-4 = poor, 5-6 = acceptable, 7-8 = good, 9-10 = excellent.
Verdict: "pass" if score >= 6, "fail" if score < 6."""


def critic_agent(state: ResearchState) -> dict:
    """Critically review the research summary and score it."""
    print("\n🔬 Critic Agent: Reviewing summary quality...")

    if not state.get("summaries"):
        return {
            "critique": "No summary to review.",
            "quality_score": 0.0,
        }

    summary = "\n\n".join(state["summaries"])

    prompt = USER_PROMPT_TEMPLATE.format(
        query=state["query"],
        summary=summary,
    )

    try:
        response = llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )

        # Strip any markdown code blocks if present
        text = response.content.strip()
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*", "", text)
        text = text.strip()

        result = json.loads(text)

        score = float(result.get("score", 5))
        verdict = result.get("verdict", "pass")
        issues = result.get("issues", [])
        reasoning = result.get("reasoning", "")

        critique_text = f"Score: {score}/10 | Verdict: {verdict}\n"
        critique_text += f"Reasoning: {reasoning}\n"
        if issues:
            critique_text += f"Issues: {', '.join(issues)}"

        print(f"   ✅ Score: {score}/10 | Verdict: {verdict}")
        return {
            "critique": critique_text,
            "quality_score": score,
        }

    except json.JSONDecodeError as e:
        print(f"   ⚠️  JSON parse error: {e}. Defaulting to score 6.")
        return {
            "critique": "Could not parse critic response.",
            "quality_score": 6.0,
        }
    except Exception as e:
        print(f"   ❌ Critic failed: {e}")
        return {"critique": str(e), "quality_score": 5.0}