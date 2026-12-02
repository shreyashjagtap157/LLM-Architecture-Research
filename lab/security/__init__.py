"""Security utilities for the laboratory.

Provides deny-by-default runtime guards: offline operation (no outbound
network I/O during training or inference) and secret scanning. These support
the mission-critical engineering requirements in GRADES.md (SP-1, EN-6) and
the threat model in docs/security/THREAT-MODEL.md.
"""
