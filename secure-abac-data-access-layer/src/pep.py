import copy
from typing import Dict, Any, Tuple
from src.models import AccessRequest, PolicyDecision
from src.pdp import PolicyDecisionPoint
from src.audit_logger import AuditLogger
from data.sample_datasets import SAMPLE_TABLES


class PolicyEnforcementPoint:
    """Intercepts data queries, consults the PDP, enforces row/column obligations, and logs outcomes."""

    def __init__(self, pdp: PolicyDecisionPoint, audit_logger: AuditLogger):
        self.pdp = pdp
        self.audit_logger = audit_logger

    def execute_query(self, request: AccessRequest) -> Tuple[PolicyDecision, Dict[str, Any]]:
        decision = self.pdp.evaluate(request)

        if decision.effect == "DENY":
            self.audit_logger.log_decision(request, decision, rows_returned=0)
            return decision, {"status": "ACCESS_DENIED", "rows": []}

        table = SAMPLE_TABLES.get(request.resource.resource_id)
        if not table:
            self.audit_logger.log_decision(request, decision, rows_returned=0)
            return decision, {"status": "NOT_FOUND", "rows": []}

        rows = copy.deepcopy(table["rows"])
        obligations = decision.obligations

        # 1. Enforce Tenant Row-Level Isolation (unless platform_admin)
        if request.subject.role != "platform_admin":
            rows = [r for r in rows if r.get("tenant_id") == request.subject.tenant_id]

        # 2. Enforce Regional Row-Level Filtering
        if obligations.get("row_filter_region_if_not_global") and "ALL" not in request.subject.allowed_regions:
            rows = [r for r in rows if r.get("region") in request.subject.allowed_regions]

        # 3. Enforce Dynamic Column-Level PII Masking
        should_mask = False
        if obligations.get("mask_pii_always"):
            should_mask = True
        elif "mask_pii_if_department_neq" in obligations:
            exempt_depts = obligations["mask_pii_if_department_neq"]
            if request.subject.department not in exempt_depts:
                should_mask = True

        pii_cols = request.resource.pii_columns
        if should_mask and pii_cols:
            for row in rows:
                for col in pii_cols:
                    if col in row:
                        row[col] = "***MASKED***"

        self.audit_logger.log_decision(request, decision, rows_returned=len(rows))
        return decision, {
            "status": "SUCCESS",
            "masked_columns": pii_cols if should_mask else [],
            "rows": rows
        }
