import sys
import os

# Ensure root project path is importable when executed directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import SubjectAttributes, ResourceAttributes, EnvironmentAttributes, AccessRequest
from src.pdp import PolicyDecisionPoint
from src.pep import PolicyEnforcementPoint
from src.audit_logger import AuditLogger
from data.sample_datasets import SAMPLE_TABLES


PERSONAS = {
    "1": SubjectAttributes(
        user_id="maya.lin",
        tenant_id="tenant_acme",
        role="data_analyst",
        department="finance",
        employment_type="internal",
        clearance_level=3,
        allowed_regions=["NA", "EU"]
    ),
    "2": SubjectAttributes(
        user_id="raj.patel",
        tenant_id="tenant_acme",
        role="compliance_officer",
        department="compliance",
        employment_type="internal",
        clearance_level=4,
        allowed_regions=["ALL"]
    ),
    "3": SubjectAttributes(
        user_id="carlos.silva",
        tenant_id="tenant_acme",
        role="bi_partner",
        department="external_vendor",
        employment_type="external_partner",
        clearance_level=2,
        allowed_regions=["NA"]
    ),
    "4": SubjectAttributes(
        user_id="eve.mallory",
        tenant_id="tenant_globex",
        role="data_analyst",
        department="sales",
        employment_type="internal",
        clearance_level=4,
        allowed_regions=["ALL"]
    )
}


def get_resource(table_name: str) -> ResourceAttributes:
    meta = SAMPLE_TABLES[table_name]["metadata"]
    return ResourceAttributes(
        resource_id=meta["resource_id"],
        tenant_id=meta["tenant_id"],
        classification=meta["classification"],
        required_clearance=meta["required_clearance"],
        pii_columns=meta["pii_columns"]
    )


def print_result(title: str, req: AccessRequest, pep: PolicyEnforcementPoint):
    print("=" * 78)
    print(f"SCENARIO: {title}")
    print(f"Subject : {req.subject.user_id} | Tenant={req.subject.tenant_id} | Dept={req.subject.department} | "
          f"Type={req.subject.employment_type} | Clearance={req.subject.clearance_level} | Regions={req.subject.allowed_regions}")
    print(f"Resource: {req.resource.resource_id} (Tenant={req.resource.tenant_id}, Class={req.resource.classification}, "
          f"ReqClearance={req.resource.required_clearance})")
    print(f"Context : Action={req.action} | HourUTC={req.environment.hour_utc}:00 | CorpVPN={req.environment.is_corp_vpn}")

    decision, result = pep.execute_query(req)
    print(f"DECISION: [{decision.effect}] via {decision.matched_rule_id}")
    print(f"REASON  : {decision.reason}")

    if decision.effect == "ALLOW":
        print(f"MASKING : {result.get('masked_columns')}")
        print(f"ROWS ({len(result['rows'])}):")
        for r in result["rows"]:
            print(f"   -> {r}")
    print()


def run_automated_demo():
    pdp = PolicyDecisionPoint()
    logger = AuditLogger()
    pep = PolicyEnforcementPoint(pdp, logger)

    # Scenario 1: Internal Finance Analyst (Clearance 3, NA+EU) reading customer_pii during business hours -> ALLOW with PII masked & APAC/Globex filtered out
    print_result(
        "1. Internal Finance Analyst querying Customer PII (Allowed, but PII Masked & Region Scoped)",
        AccessRequest(
            subject=PERSONAS["1"],
            resource=get_resource("customer_pii"),
            action="query",
            environment=EnvironmentAttributes(hour_utc=14, is_corp_vpn=True)
        ),
        pep
    )

    # Scenario 2: Internal Compliance Officer (Clearance 4, ALL regions) reading customer_pii -> ALLOW with Unmasked PII
    print_result(
        "2. Internal Compliance Officer querying Customer PII (Allowed, Full Unmasked Access)",
        AccessRequest(
            subject=PERSONAS["2"],
            resource=get_resource("customer_pii"),
            action="read",
            environment=EnvironmentAttributes(hour_utc=15, is_corp_vpn=True)
        ),
        pep
    )

    # Scenario 3: External Partner querying revenue_metrics -> ALLOW, restricted only to NA region
    print_result(
        "3. External Partner querying Revenue Metrics (Allowed, NA Region Only)",
        AccessRequest(
            subject=PERSONAS["3"],
            resource=get_resource("revenue_metrics"),
            action="query",
            environment=EnvironmentAttributes(hour_utc=11, is_corp_vpn=False)
        ),
        pep
    )

    # Scenario 4: External Partner attempting to EXPORT revenue_metrics -> DENY
    print_result(
        "4. External Partner attempting to EXPORT Revenue Metrics (Denied by Partner Policy)",
        AccessRequest(
            subject=PERSONAS["3"],
            resource=get_resource("revenue_metrics"),
            action="export",
            environment=EnvironmentAttributes(hour_utc=11, is_corp_vpn=False)
        ),
        pep
    )

    # Scenario 5: Cross-Tenant Access Attempt (Globex analyst requesting Acme data) -> DENY
    print_result(
        "5. Cross-Tenant Access Attempt (Globex User requesting Acme Revenue)",
        AccessRequest(
            subject=PERSONAS["4"],
            resource=get_resource("revenue_metrics"),
            action="read",
            environment=EnvironmentAttributes(hour_utc=12, is_corp_vpn=True)
        ),
        pep
    )

    # Scenario 6: After-hours access to Confidential PII without VPN -> DENY
    print_result(
        "6. Compliance Officer accessing Confidential PII at 02:00 UTC without VPN (Denied by Environment Policy)",
        AccessRequest(
            subject=PERSONAS["2"],
            resource=get_resource("customer_pii"),
            action="read",
            environment=EnvironmentAttributes(hour_utc=2, is_corp_vpn=False)
        ),
        pep
    )

    print(f"All 6 access decisions audited to: {os.path.abspath(logger.log_path)}")


def interactive_cli():
    pdp = PolicyDecisionPoint()
    logger = AuditLogger()
    pep = PolicyEnforcementPoint(pdp, logger)

    while True:
        print("\n--- Interactive ABAC Policy Evaluator ---")
        print("Select Persona:")
        print("  1) maya.lin (Internal Finance Analyst | Acme | Clearance 3 | Regions: NA, EU)")
        print("  2) raj.patel (Internal Compliance Officer | Acme | Clearance 4 | Regions: ALL)")
        print("  3) carlos.silva (External BI Partner | Acme | Clearance 2 | Regions: NA)")
        print("  4) eve.mallory (Cross-Tenant Analyst | Globex | Clearance 4 | Regions: ALL)")
        print("  q) Quit")
        choice = input("Choice [1-4/q]: ").strip().lower()
        if choice == "q":
            break
        if choice not in PERSONAS:
            print("Invalid choice.")
            continue

        table_choice = input("Table (revenue_metrics / customer_pii): ").strip()
        if table_choice not in SAMPLE_TABLES:
            print("Unknown table.")
            continue

        action = input("Action (read / query / export): ").strip()
        hour = int(input("Current Hour UTC (0-23, e.g. 14 for business hours, 2 for night): ").strip())
        vpn = input("On Corporate VPN? (y/n): ").strip().lower() == "y"

        req = AccessRequest(
            subject=PERSONAS[choice],
            resource=get_resource(table_choice),
            action=action,
            environment=EnvironmentAttributes(hour_utc=hour, is_corp_vpn=vpn)
        )
        print_result("Interactive Policy Evaluation", req, pep)


if __name__ == "__main__":
    run_automated_demo()
    if sys.stdin.isatty():
        ans = input("\nLaunch interactive CLI tester? (y/n): ").strip().lower()
        if ans == "y":
            interactive_cli()
