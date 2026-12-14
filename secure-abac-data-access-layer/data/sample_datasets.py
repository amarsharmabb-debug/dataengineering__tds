SAMPLE_TABLES = {
    "revenue_metrics": {
        "metadata": {
            "resource_id": "revenue_metrics",
            "tenant_id": "tenant_acme",
            "classification": "internal",
            "required_clearance": 2,
            "pii_columns": []
        },
        "rows": [
            {"tenant_id": "tenant_acme", "region": "NA", "quarter": "2026-Q1", "product": "CloudCore", "revenue_usd": 420000},
            {"tenant_id": "tenant_acme", "region": "EU", "quarter": "2026-Q1", "product": "CloudCore", "revenue_usd": 315000},
            {"tenant_id": "tenant_acme", "region": "APAC", "quarter": "2026-Q1", "product": "DataVault", "revenue_usd": 198000},
            {"tenant_id": "tenant_globex", "region": "NA", "quarter": "2026-Q1", "product": "SecOps", "revenue_usd": 890000}
        ]
    },
    "customer_pii": {
        "metadata": {
            "resource_id": "customer_pii",
            "tenant_id": "tenant_acme",
            "classification": "confidential",
            "required_clearance": 3,
            "pii_columns": ["customer_name", "email", "ssn_last4"]
        },
        "rows": [
            {
                "tenant_id": "tenant_acme",
                "region": "NA",
                "customer_id": "CUST-101",
                "customer_name": "Alice Vance",
                "email": "alice.vance@example.com",
                "ssn_last4": "4821",
                "lifetime_value": 14500
            },
            {
                "tenant_id": "tenant_acme",
                "region": "EU",
                "customer_id": "CUST-102",
                "customer_name": "Lukas Meyer",
                "email": "lukas.meyer@example.de",
                "ssn_last4": "9104",
                "lifetime_value": 22300
            },
            {
                "tenant_id": "tenant_globex",
                "region": "NA",
                "customer_id": "CUST-999",
                "customer_name": "Claire Sterling",
                "email": "claire@globex.io",
                "ssn_last4": "7732",
                "lifetime_value": 54000
            }
        ]
    }
}
