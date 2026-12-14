from dataclasses import dataclass, field
from typing import Dict, Any, List


@dataclass
class SubjectAttributes:
    user_id: str
    tenant_id: str
    role: str
    department: str
    employment_type: str  # "internal" | "external_partner"
    clearance_level: int  # 1 (Public) to 4 (Restricted)
    allowed_regions: List[str] = field(default_factory=lambda: ["ALL"])


@dataclass
class ResourceAttributes:
    resource_id: str
    tenant_id: str
    classification: str  # "public" | "internal" | "confidential" | "restricted"
    required_clearance: int
    pii_columns: List[str] = field(default_factory=list)


@dataclass
class EnvironmentAttributes:
    hour_utc: int
    is_corp_vpn: bool
    ip_address: str = "10.0.0.1"


@dataclass
class AccessRequest:
    subject: SubjectAttributes
    resource: ResourceAttributes
    action: str  # "read" | "query" | "export" | "delete"
    environment: EnvironmentAttributes


@dataclass
class PolicyDecision:
    effect: str  # "ALLOW" | "DENY"
    matched_rule_id: str
    reason: str
    obligations: Dict[str, Any] = field(default_factory=dict)
