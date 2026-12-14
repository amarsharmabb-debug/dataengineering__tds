# Secure Data Access Layer with Attribute-Based Access Control (ABAC)

## Overview
A multi-tenant analytics data access layer implementing **Attribute-Based Access Control (ABAC)**. It evaluates requests dynamically across **User (Subject)**, **Resource**, **Action**, and **Environment** attributes using a Policy Decision Point (PDP), enforces row-level and column-level masking via a Policy Enforcement Point (PEP), logs every decision in structured JSONL audit logs, and provides an interactive CLI demo.

## Project Structure
```text
secure-abac-data-access-layer/
├── README.md
├── policies/
│   └── abac_policies.json        # Declarative ABAC rules (tenant isolation, clearance, PII masking, business hours)
├── data/
│   └── sample_datasets.py        # Multi-tenant analytics tables (revenue_metrics, customer_pii)
├── src/
│   ├── models.py                 # Subject, Resource, Environment, AccessRequest, Decision models
│   ├── pdp.py                    # Policy Decision Point (PDP) evaluation engine
│   ├── pep.py                    # Policy Enforcement Point (PEP) + row/column filtering
│   ├── audit_logger.py           # Structured compliance audit logger
│   └── cli_demo.py               # Interactive CLI & automated persona simulation
└── tests/
    └── test_abac.py              # Unit tests verifying allow, deny, and masking scenarios
```

## Quickstart (Zero External Dependencies — Python 3.9+ Standard Library Only)
1. **Run the automated 3-persona simulation & interactive CLI:**
   ```bash
   python src/cli_demo.py
   ```
2. **Run automated unit tests:**
   ```bash
   python -m unittest discover -s tests
   ```
3. **Inspect audit logs:**
   Generated automatically at `logs/abac_audit.jsonl`.
