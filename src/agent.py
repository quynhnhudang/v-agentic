"""
agent.py
--------
Multi-Agent Engine for FieldOps-Agentic Engine, built with LangGraph.

Graph shape:

    START -> extract_entities -> router --(escalate)--> escalation_node -> END
                                        \\
                                         --(auto_resolve)--> graph_retrieval
                                                                  |
                                                                  v
                                                          severity_classification
                                                                  |
                                                                  v
                                                              action_node -> END

Each node reads/writes a shared, typed `FieldOpsState` TypedDict. Nodes
are pure functions of state -> partial state update, which keeps them
independently unit-testable.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from src.config import settings
from src.graph_db.neo4j_client import Neo4jClient, neo4j_client
from src.models.severity_model import (
    SeverityPredictor,
    TelemetryFeatures,
    severity_predictor,
)

logger = logging.getLogger(__name__)

_EQUIPMENT_ID_PATTERN = re.compile(
    r"\b(?:CELL-TWR|RTR|SW)-\d{3,5}\b", flags=re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

class FieldOpsState(TypedDict, total=False):
    """Shared state threaded through every node in the graph."""

    user_query: str                      # Raw transcribed technician query
    equipment_id: str | None             # Extracted equipment identifier
    route: Literal["escalate", "auto_resolve"]
    graph_context: dict[str, Any]        # Neo4j downstream-impact result
    severity_label: str                  # e.g. "P1-Critical"
    severity_confidence: float
    final_decision: dict[str, Any]       # Structured Next-Best-Action payload
    error: str | None                    # Populated if a node hits a recoverable error


# ---------------------------------------------------------------------------
# LLM client (shared across nodes that need one)
# ---------------------------------------------------------------------------

def _build_llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url="https://api.groq.com/openai/v1",
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Node: Entity Extraction
# ---------------------------------------------------------------------------

def extract_entities_node(state: FieldOpsState) -> dict[str, Any]:
    """
    Extract the equipment_id from the free-text technician query.
    Tries a fast regex match first (cheap, deterministic); falls back to an
    LLM call only if regex finds nothing, to minimize latency/cost.
    """
    query = state["user_query"]
    match = _EQUIPMENT_ID_PATTERN.search(query)
    if match:
        equipment_id = match.group(0).upper()
        logger.info("Extracted equipment_id via regex: %s", equipment_id)
        return {"equipment_id": equipment_id}

    logger.info("No equipment_id match via regex; falling back to LLM extraction.")
    llm = _build_llm()
    prompt = (
        "Extract the network equipment identifier (e.g. CELL-TWR-1042, "
        "RTR-8891, SW-2210) mentioned in the technician's message below. "
        "Respond with ONLY the identifier, or the literal string NONE if "
        f"no identifier is present.\n\nMessage: {query}"
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        candidate = response.content.strip().upper()
        equipment_id = None if candidate == "NONE" else candidate
    except Exception:  # noqa: BLE001
        logger.exception("LLM entity extraction failed; proceeding without equipment_id.")
        equipment_id = None

    return {"equipment_id": equipment_id}


# ---------------------------------------------------------------------------
# Node: Router
# ---------------------------------------------------------------------------

_ESCALATION_KEYWORDS = (
    "explosion", "fire", "injury", "injured", "electrocut", "gas leak",
    "downed line", "live wire", "emergency", "life safety",
)


def router_node(state: FieldOpsState) -> dict[str, Any]:
    """
    Decide whether the query requires immediate human/manager escalation
    (e.g. safety-critical incidents) or can proceed through automated
    graph + ML resolution.
    """
    query_lower = state["user_query"].lower()

    if any(keyword in query_lower for keyword in _ESCALATION_KEYWORDS):
        logger.warning("Escalation keyword detected; routing to manager escalation.")
        return {"route": "escalate"}

    if not state.get("equipment_id"):
        logger.info("No equipment_id resolved; routing to manager escalation.")
        return {"route": "escalate"}

    return {"route": "auto_resolve"}


def route_decision(state: FieldOpsState) -> Literal["escalate", "auto_resolve"]:
    """Conditional-edge selector function (reads pre-computed route)."""
    return state.get("route", "escalate")


# ---------------------------------------------------------------------------
# Node: Manager Escalation (terminal, for the "escalate" branch)
# ---------------------------------------------------------------------------

def escalation_node(state: FieldOpsState) -> dict[str, Any]:
    """Produce a final decision payload directing the technician to escalate."""
    decision = {
        "summary": (
            "This request requires manager/NOC escalation rather than "
            "automated resolution (safety-relevant language detected or "
            "equipment could not be identified)."
        ),
        "resolution_steps": [
            "Do not attempt further remote remediation.",
            "Contact the Network Operations Center (NOC) on the emergency line.",
            "Provide your location, equipment ID (if known), and a description "
            "of the observed conditions.",
        ],
        "safety_warnings": [
            "If there is any risk to personal safety (fire, live electrical, "
            "structural damage), evacuate the area immediately and call 911.",
        ],
        "severity": "P1-Critical" if state.get("route") == "escalate" else "Unknown",
        "requires_human_escalation": True,
    }
    return {"final_decision": decision}


# ---------------------------------------------------------------------------
# Node: Graph Retrieval (Neo4j)
# ---------------------------------------------------------------------------

def graph_retrieval_node(
    state: FieldOpsState, client: Neo4jClient | None = None
) -> dict[str, Any]:
    """
    Query Neo4j for the downstream network topology impacted by the
    identified equipment_id.
    """
    client = client or neo4j_client
    equipment_id = state.get("equipment_id")
    if not equipment_id:
        return {"graph_context": {}, "error": "No equipment_id available for graph lookup."}

    try:
        results = client.get_downstream_impact(equipment_id)
        graph_context = results[0] if results else {}
        if not graph_context:
            logger.warning("No graph context found for equipment_id=%s", equipment_id)
        return {"graph_context": graph_context}
    except Exception as exc:  # noqa: BLE001
        logger.exception("Neo4j graph retrieval failed for %s", equipment_id)
        return {"graph_context": {}, "error": f"Graph retrieval failed: {exc}"}


# ---------------------------------------------------------------------------
# Node: Severity Classification (PyTorch)
# ---------------------------------------------------------------------------

def severity_classification_node(
    state: FieldOpsState, predictor: SeverityPredictor | None = None
) -> dict[str, Any]:
    """
    Build a feature vector from the graph context's latest telemetry and
    run it through the PyTorch severity classifier.
    """
    predictor = predictor or severity_predictor
    graph_context = state.get("graph_context", {})

    # In a full system, feature values would come from the ETL'd telemetry
    # store per equipment. Here we derive a representative feature set
    # from whatever the graph node currently reports, with safe defaults.
    downstream = graph_context.get("downstream_impact", [])
    packet_loss = next(
        (d["last_metric_value"] for d in downstream if d.get("last_metric_name") == "packet_loss"),
        5.0,
    )
    features = TelemetryFeatures(packet_loss_pct=float(packet_loss))

    label, confidence = predictor.predict(features)
    return {"severity_label": label.value, "severity_confidence": confidence}


# ---------------------------------------------------------------------------
# Node: Action Node (LLM -> structured JSON Next-Best-Action)
# ---------------------------------------------------------------------------

_ACTION_SYSTEM_PROMPT = """You are a senior telecom field-operations assistant.
Given a technician's query, the affected equipment's downstream network \
topology, and an ML-derived severity classification, produce a single \
JSON object (no prose, no markdown fences) with exactly these keys:
  - "summary": a one or two sentence plain-English summary of the issue
  - "resolution_steps": an ordered list of concrete, actionable steps
  - "safety_warnings": a list of relevant safety warnings (can be empty)
  - "severity": the severity label as given
  - "requires_human_escalation": boolean, false for this automated path
Respond with ONLY the JSON object."""


def action_node(state: FieldOpsState) -> dict[str, Any]:
    """Generate the final structured Next-Best-Action JSON via the LLM."""
    llm = _build_llm(temperature=0.2)

    user_content = json.dumps(
        {
            "technician_query": state["user_query"],
            "equipment_id": state.get("equipment_id"),
            "graph_context": state.get("graph_context", {}),
            "severity_label": state.get("severity_label", "Unknown"),
            "severity_confidence": state.get("severity_confidence", 0.0),
        }
    )

    try:
        response = llm.invoke(
            [
                SystemMessage(content=_ACTION_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
        )
        raw_text = response.content.strip()
        # Defensive parsing: strip accidental code fences if the model adds them.
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            raw_text = raw_text.split("\n", 1)[-1] if raw_text.lower().startswith("json") else raw_text
        decision = json.loads(raw_text)
    except (json.JSONDecodeError, Exception) as exc:  # noqa: BLE001
        logger.exception("Action node LLM call/parsing failed: %s", exc)
        decision = {
            "summary": "Automated action generation failed; manual review required.",
            "resolution_steps": [
                "Escalate to NOC for manual assessment.",
            ],
            "safety_warnings": [],
            "severity": state.get("severity_label", "Unknown"),
            "requires_human_escalation": True,
        }

    return {"final_decision": decision}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_agent_graph():
    """Compile and return the LangGraph StateGraph for the FieldOps engine."""
    graph = StateGraph(FieldOpsState)

    graph.add_node("extract_entities", extract_entities_node)
    graph.add_node("router", router_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("graph_retrieval", graph_retrieval_node)
    graph.add_node("severity_classification", severity_classification_node)
    graph.add_node("action", action_node)

    graph.set_entry_point("extract_entities")
    graph.add_edge("extract_entities", "router")

    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "escalate": "escalation",
            "auto_resolve": "graph_retrieval",
        },
    )

    graph.add_edge("escalation", END)
    graph.add_edge("graph_retrieval", "severity_classification")
    graph.add_edge("severity_classification", "action")
    graph.add_edge("action", END)

    return graph.compile()


# Module-level compiled graph, reused by the FastAPI gateway.
fieldops_agent = build_agent_graph()


def run_agent(user_query: str) -> dict[str, Any]:
    """Convenience entrypoint: run the full graph for a single query."""
    initial_state: FieldOpsState = {"user_query": user_query}
    final_state = fieldops_agent.invoke(initial_state)
    return final_state.get("final_decision", {
        "summary": "No decision was generated.",
        "resolution_steps": [],
        "safety_warnings": [],
        "severity": "Unknown",
        "requires_human_escalation": True,
    })
