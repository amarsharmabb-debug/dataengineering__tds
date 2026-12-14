import json
import os
from datetime import datetime, timezone
from src.models import AccessRequest, PolicyDecision


class AuditLogger:
    def __init__(self, log_path: str = "logs/abac_audit.jsonl"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def log_decision(self, request: AccessRequest, decision: PolicyDecision, rows_returned: int = 0) -> dict:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "decision": decision.effect,
            "matched_rule": decision.matched_rule_id,
            "reason": decision.reason,
            "obligations": decision.obligations,
            "rows_returned": rows_returned,
            "subject": {
                "user_id": request.subject.user_id,
                "tenant_id": request.subject.tenant_id,
                "role": request.subject.role,
                "department": request.subject.department,
                "employment_type": request.subject.employment_type,
                "clearance_level": request.subject.clearance_level,
                "allowed_regions": request.subject.allowed_regions,
            },
            "resource": {
                "resource_id": request.resource.resource_id,
                "tenant_id": request.resource.tenant_id,
                "classification": request.resource.classification,
                "required_clearance": request.resource.required_clearance,
            },
            "action": request.action,
            "environment": {
                "hour_utc": request.environment.hour_utc,
                "is_corp_vpn": request.environment.is_corp_vpn,
                "ip_address": request.environment.ip_address,
            },
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry
