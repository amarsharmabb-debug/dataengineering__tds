import json
from pathlib import Path
from src.models import AccessRequest, PolicyDecision


class PolicyDecisionPoint:
    """Evaluates ABAC policies using a deny-overrides combining algorithm."""

    def __init__(self, policy_path: str = "policies/abac_policies.json"):
        with open(Path(policy_path), "r", encoding="utf-8") as f:
            self.policy_set = json.load(f)
        # Sort rules by priority descending
        self.rules = sorted(self.policy_set["rules"], key=lambda r: r.get("priority", 0), reverse=True)

    def _matches_conditions(self, conditions: dict, req: AccessRequest) -> bool:
        subj, res, env = req.subject, req.resource, req.environment

        for key, expected in conditions.items():
            if key == "subject.role":
                if subj.role != expected:
                    return False
            elif key == "subject.role_neq":
                if subj.role == expected:
                    return False
            elif key == "subject.employment_type":
                if subj.employment_type != expected:
                    return False
            elif key == "match_tenant":
                is_match = (subj.tenant_id == res.tenant_id)
                if is_match != expected:
                    return False
            elif key == "action":
                if req.action != expected:
                    return False
            elif key == "action_in":
                if req.action not in expected:
                    return False
            elif key == "resource.classification_in":
                if res.classification not in expected:
                    return False
            elif key == "resource.classification_neq":
                if res.classification == expected:
                    return False
            elif key == "environment.is_corp_vpn":
                if env.is_corp_vpn != expected:
                    return False
            elif key == "outside_business_hours_without_vpn":
                outside_hours = not (8 <= env.hour_utc <= 20)
                condition_met = outside_hours and (not env.is_corp_vpn)
                if condition_met != expected:
                    return False
            elif key == "insufficient_clearance":
                insufficient = subj.clearance_level < res.required_clearance
                if insufficient != expected:
                    return False
            elif key == "sufficient_clearance":
                sufficient = subj.clearance_level >= res.required_clearance
                if sufficient != expected:
                    return False
        return True

    def evaluate(self, request: AccessRequest) -> PolicyDecision:
        allow_candidate = None

        for rule in self.rules:
            if self._matches_conditions(rule.get("conditions", {}), request):
                if rule["effect"] == "DENY":
                    # Deny-overrides: immediately return DENY
                    return PolicyDecision(
                        effect="DENY",
                        matched_rule_id=rule["id"],
                        reason=rule["description"],
                        obligations={}
                    )
                elif rule["effect"] == "ALLOW" and allow_candidate is None:
                    allow_candidate = PolicyDecision(
                        effect="ALLOW",
                        matched_rule_id=rule["id"],
                        reason=rule["description"],
                        obligations=rule.get("obligations", {})
                    )

        if allow_candidate:
            return allow_candidate

        # Zero-trust default deny
        return PolicyDecision(
            effect="DENY",
            matched_rule_id="DEFAULT-DENY",
            reason="No matching ALLOW policy found for the given attribute combination.",
            obligations={}
        )
