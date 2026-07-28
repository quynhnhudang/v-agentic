"""
test_agent.py
-------------
Unit tests covering deterministic, non-LLM-dependent logic in the agent
graph: entity regex extraction, router decisioning, and the PyTorch
severity classifier. LLM-backed nodes (extract via fallback, action_node)
are intentionally not exercised here to keep tests offline/deterministic;
they would be covered by integration tests with a mocked ChatOpenAI.
"""

from __future__ import annotations

import pytest

from src.agent import (
    FieldOpsState,
    escalation_node,
    extract_entities_node,
    route_decision,
    router_node,
)
from src.models.severity_model import SeverityLabel, TelemetryFeatures, SeverityPredictor


class TestEntityExtraction:
    def test_extracts_cell_tower_id(self) -> None:
        state: FieldOpsState = {"user_query": "CELL-TWR-1042 is showing signal loss"}
        result = extract_entities_node(state)
        assert result["equipment_id"] == "CELL-TWR-1042"

    def test_extracts_router_id_case_insensitive(self) -> None:
        state: FieldOpsState = {"user_query": "router rtr-8891 seems overloaded"}
        result = extract_entities_node(state)
        assert result["equipment_id"] == "RTR-8891"


class TestRouter:
    def test_routes_to_escalate_on_safety_keyword(self) -> None:
        state: FieldOpsState = {
            "user_query": "there is a fire near SW-2210",
            "equipment_id": "SW-2210",
        }
        result = router_node(state)
        assert result["route"] == "escalate"

    def test_routes_to_escalate_when_no_equipment_id(self) -> None:
        state: FieldOpsState = {"user_query": "something is broken", "equipment_id": None}
        result = router_node(state)
        assert result["route"] == "escalate"

    def test_routes_to_auto_resolve_for_normal_query(self) -> None:
        state: FieldOpsState = {
            "user_query": "RTR-8891 is showing high packet loss",
            "equipment_id": "RTR-8891",
        }
        result = router_node(state)
        assert result["route"] == "auto_resolve"

    def test_route_decision_reads_state(self) -> None:
        assert route_decision({"route": "escalate"}) == "escalate"
        assert route_decision({"route": "auto_resolve"}) == "auto_resolve"


class TestEscalationNode:
    def test_produces_human_escalation_payload(self) -> None:
        state: FieldOpsState = {"user_query": "fire near tower", "route": "escalate"}
        result = escalation_node(state)
        decision = result["final_decision"]
        assert decision["requires_human_escalation"] is True
        assert "resolution_steps" in decision
        assert "safety_warnings" in decision


class TestSeverityPredictor:
    @pytest.mark.parametrize(
        "packet_loss,expected_min_severity",
        [
            (0.5, SeverityLabel.P4_LOW),
            (25.0, SeverityLabel.P1_CRITICAL),
        ],
    )
    def test_severity_scales_with_packet_loss(
        self, packet_loss: float, expected_min_severity: SeverityLabel
    ) -> None:
        predictor = SeverityPredictor()
        features = TelemetryFeatures(packet_loss_pct=packet_loss)
        label, confidence = predictor.predict(features)
        assert label == expected_min_severity
        assert 0.0 <= confidence <= 1.0
