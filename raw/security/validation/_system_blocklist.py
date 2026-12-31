"""
Shared always-blocked path list — credential/system directories that no guard
should ever grant access to, regardless of allowlist config.

Shared by WorkspaceGuard (file read/write) and OSGuard (launching apps,
opening paths) so the two guards can't drift out of sync on what "always
blocked" means.
"""
from __future__ import annotations

SYSTEM_BLOCKED = [
    "~/.ssh",
    "~/.aws",
    "~/.kube",
    "~/.gnupg",
    "/etc",
    "/System",
    "/proc",
    "/sys",
    "/dev",
    "C:/Windows",
    "C:/Program Files",
    "C:/Program Files (x86)",
]
