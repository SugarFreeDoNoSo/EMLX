## Decisions
Use a dev6 build to distinguish the migration. Rename the binding distribution only. Preserve the Rust core, repository, Apache-2.0 and numerical semantics. Upgrade the binding dependencies for standard CPython 3.14. The previous experimental imports were local only. Use a fresh venv rather than mixing old and new distributions. Freeze M7 and M10 raw records.

The M10 matrix is a test target. Fail closed on missing wheels, unsupported ABI or runner, failed parity, nonreproducible fixed-path builds, or missing owner approval. Release environments and trusted publishers are future owner actions.
