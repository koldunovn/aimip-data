"""Re-export shim for the standalone ``aimip-intake-icechunk`` package.

This module used to host ``IcechunkSource`` directly. As of Phase 2A the
driver lives in its own package (``aimip-intake-icechunk`` on PyPI) so
read-only consumers don't need the build-side machinery. This shim keeps
``from aimip_catalog.intake_icechunk import IcechunkSource`` working for
internal users and for catalog YAMLs that still reference the old dotted
path ``aimip_catalog.intake_icechunk.IcechunkSource``.

New code (and the YAML emitter once the standalone package is published to
PyPI) should import directly from :mod:`aimip_intake_icechunk`.
"""

from aimip_intake_icechunk import IcechunkSource

__all__ = ["IcechunkSource"]
