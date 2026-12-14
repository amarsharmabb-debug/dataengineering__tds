import unittest
import os
from src.models import SubjectAttributes, ResourceAttributes, EnvironmentAttributes, AccessRequest
from src.pdp import PolicyDecisionPoint
from src.pep import PolicyEnforcementPoint
from src.audit_logger import AuditLogger
from data.sample_datasets import SAMPLE_TABLES


class TestABACAccessLayer(unittest.TestCase):
    def setUp(self):
        self.test_log = "logs/test_audit.jsonl"
        if os.path.exists(self.test_log):
            os.remove(self.test_log)
        self.pdp = PolicyDecisionPoint("policies/abac_policies.json")
        self.logger = AuditLogger(self.test_log)
        self.pep = PolicyEnforcementPoint(self.pdp, self.logger)

    def _res(self, name):
        m = SAMPLE_TABLES[name]["metadata"]
        return ResourceAttributes(m["resource_id"], m["tenant_id"], m["classification"], m["required_clearance"], m["pii_columns"])

    def test_tenant_isolation_deny(self):
        subj = SubjectAttributes("u1", "tenant_globex", "data_analyst", "finance", "internal", 4, ["ALL"])
        req = AccessRequest(subj, self._res("revenue_metrics"), "read", EnvironmentAttributes(12, True))
        decision, result = self.pep.execute_query(req)
        self.assertEqual(decision.effect, "DENY")
        self.assertEqual(decision.matched_rule_id, "RULE-001-TENANT-ISOLATION")
        self.assertEqual(result["rows"], [])

    def test_analyst_pii_masked_and_region_filtered(self):
        subj = SubjectAttributes("maya", "tenant_acme", "data_analyst", "finance", "internal", 3, ["NA"])
        req = AccessRequest(subj, self._res("customer_pii"), "query", EnvironmentAttributes(14, True))
        decision, result = self.pep.execute_query(req)
        self.assertEqual(decision.effect, "ALLOW")
        self.assertEqual(len(result["rows"]), 1)
        self.assertEqual(result["rows"][0]["region"], "NA")
        self.assertEqual(result["rows"][0]["email"], "***MASKED***")

    def test_compliance_unmasked_pii(self):
        subj = SubjectAttributes("raj", "tenant_acme", "compliance_officer", "compliance", "internal", 4, ["ALL"])
        req = AccessRequest(subj, self._res("customer_pii"), "read", EnvironmentAttributes(14, True))
        decision, result = self.pep.execute_query(req)
        self.assertEqual(decision.effect, "ALLOW")
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(result["rows"][0]["email"], "alice.vance@example.com")

    def test_after_hours_without_vpn_deny(self):
        subj = SubjectAttributes("raj", "tenant_acme", "compliance_officer", "compliance", "internal", 4, ["ALL"])
        req = AccessRequest(subj, self._res("customer_pii"), "read", EnvironmentAttributes(3, False))
        decision, _ = self.pep.execute_query(req)
        self.assertEqual(decision.effect, "DENY")
        self.assertEqual(decision.matched_rule_id, "RULE-003-SENSITIVE-AFTER-HOURS-BLOCK")


if __name__ == "__main__":
    unittest.main()
