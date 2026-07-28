"""
neo4j_client.py
---------------
Thin, typed wrapper around the Neo4j Python driver.

Responsibilities:
    * Own the driver lifecycle (single shared driver, verified connectivity).
    * Expose small, purpose-built query methods rather than a generic
      "run any cypher" method, so callers can't accidentally leak raw
      Cypher construction (and injection risk) into business logic.
    * Centralize error handling / logging for all graph access.
"""

from __future__ import annotations

import logging
from typing import Any

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

from src.config import settings

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Manages a Neo4j driver instance and exposes domain-specific queries."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ) -> None:
        self._uri = uri or settings.neo4j_uri
        self._user = user or settings.neo4j_user
        self._password = password or settings.neo4j_password
        self._driver: Driver | None = None

    def connect(self) -> None:
        """Lazily initialize and verify the driver connection."""
        if self._driver is not None:
            return
        try:
            self._driver = GraphDatabase.driver(
                self._uri, auth=(self._user, self._password)
            )
            self._driver.verify_connectivity()
            logger.info("Connected to Neo4j at %s", self._uri)
        except ServiceUnavailable as exc:
            logger.error("Neo4j is unreachable at %s: %s", self._uri, exc)
            raise

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> "Neo4jClient":
        self.connect()
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema / write operations (used by the ETL pipeline)
    # ------------------------------------------------------------------

    def ensure_constraints(self) -> None:
        """Create uniqueness constraints so MERGE calls stay idempotent."""
        self.connect()
        assert self._driver is not None
        statements = [
            "CREATE CONSTRAINT equipment_id_unique IF NOT EXISTS "
            "FOR (n:Equipment) REQUIRE n.equipment_id IS UNIQUE",
        ]
        with self._driver.session() as session:
            for stmt in statements:
                session.run(stmt)
        logger.info("Neo4j constraints ensured.")

    def upsert_equipment_node(self, record: dict[str, Any]) -> None:
        """
        Upsert a single equipment node (CellTower / Router / Switch) and,
        if a parent_id is present, connect it with a FEEDS_INTO relationship
        representing downstream network dependency.
        """
        self.connect()
        assert self._driver is not None

        cypher = """
        MERGE (n:Equipment {equipment_id: $equipment_id})
        SET n.equipment_type = $equipment_type,
            n.site_name = $site_name,
            n.last_metric_name = $metric_name,
            n.last_metric_value = $metric_value,
            n.last_metric_unit = $unit,
            n.last_raw_log = $raw_log_message,
            n.last_seen = $timestamp
        WITH n
        CALL apoc.do.when(
            $parent_id IS NOT NULL AND $parent_id <> '',
            'MERGE (p:Equipment {equipment_id: $parent_id}) '
            + 'MERGE (p)-[:FEEDS_INTO]->(n) RETURN p',
            'RETURN null AS p',
            {parent_id: $parent_id, n: n}
        ) YIELD value
        RETURN n
        """
        # NOTE: apoc.do.when requires the APOC plugin. For environments
        # without APOC, use the fallback method `upsert_equipment_node_basic`.
        params = {
            "equipment_id": record["equipment_id"],
            "equipment_type": record["equipment_type"],
            "site_name": record["site_name"],
            "metric_name": record["metric_name"],
            "metric_value": record["metric_value"],
            "unit": record["unit"],
            "raw_log_message": record["raw_log_message"],
            "timestamp": record["timestamp"],
            "parent_id": record.get("parent_id") or None,
        }
        try:
            with self._driver.session() as session:
                session.run(cypher, params)
        except Neo4jError as exc:
            logger.warning(
                "APOC-based upsert failed (%s); falling back to basic upsert.",
                exc,
            )
            self.upsert_equipment_node_basic(record)

    def upsert_equipment_node_basic(self, record: dict[str, Any]) -> None:
        """APOC-free fallback: two MERGE statements instead of one conditional."""
        self.connect()
        assert self._driver is not None

        node_cypher = """
        MERGE (n:Equipment {equipment_id: $equipment_id})
        SET n.equipment_type = $equipment_type,
            n.site_name = $site_name,
            n.last_metric_name = $metric_name,
            n.last_metric_value = $metric_value,
            n.last_metric_unit = $unit,
            n.last_raw_log = $raw_log_message,
            n.last_seen = $timestamp
        """
        edge_cypher = """
        MATCH (n:Equipment {equipment_id: $equipment_id})
        MERGE (p:Equipment {equipment_id: $parent_id})
        MERGE (p)-[:FEEDS_INTO]->(n)
        """
        params = {
            "equipment_id": record["equipment_id"],
            "equipment_type": record["equipment_type"],
            "site_name": record["site_name"],
            "metric_name": record["metric_name"],
            "metric_value": record["metric_value"],
            "unit": record["unit"],
            "raw_log_message": record["raw_log_message"],
            "timestamp": record["timestamp"],
        }
        with self._driver.session() as session:
            session.run(node_cypher, params)
            if record.get("parent_id"):
                session.run(
                    edge_cypher,
                    {**params, "parent_id": record["parent_id"]},
                )

    # ------------------------------------------------------------------
    # Read operations (used by the LangGraph agent)
    # ------------------------------------------------------------------

    def get_downstream_impact(
        self, equipment_id: str, max_depth: int = 3
    ) -> list[dict[str, Any]]:
        """
        Given an equipment_id, return all downstream components that would
        be impacted if this node fails, walking FEEDS_INTO relationships
        up to `max_depth` hops.
        """
        self.connect()
        assert self._driver is not None

        cypher = f"""
        MATCH (root:Equipment {{equipment_id: $equipment_id}})
        OPTIONAL MATCH path = (root)-[:FEEDS_INTO*1..{max_depth}]->(downstream:Equipment)
        RETURN root.equipment_id AS root_id,
               root.equipment_type AS root_type,
               root.site_name AS site_name,
               collect(DISTINCT {{
                   equipment_id: downstream.equipment_id,
                   equipment_type: downstream.equipment_type,
                   last_metric_name: downstream.last_metric_name,
                   last_metric_value: downstream.last_metric_value
               }}) AS downstream_impact
        """
        with self._driver.session() as session:
            result = session.run(cypher, {"equipment_id": equipment_id})
            record = result.single()
            if record is None:
                return []
            downstream = [d for d in record["downstream_impact"] if d.get("equipment_id")]
            return [
                {
                    "root_id": record["root_id"],
                    "root_type": record["root_type"],
                    "site_name": record["site_name"],
                    "downstream_impact": downstream,
                }
            ]


# Module-level singleton reused across the FastAPI app / agent graph.
neo4j_client = Neo4jClient()
