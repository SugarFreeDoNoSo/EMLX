## Decisions
Keep per-runner source comparisons and the untreated MSVC control. Hash the canonical archive before extraction and each first wheel before installation. Check both again at collection. Isolate each runner/interpreter pair to prevent overwrites. Pin the tested checkout SHA, including the merge commit for PR builds. Trust a manifest digest only from a separately reviewed successful run on an approved revision. Fail closed on matrix drift, cancellation or missing bytes.

## Limits
Retention is temporary. Expiry requires a completely new candidate and review. The offline staging comparison relies on a fresh official response obtained by a trusted reviewer. No index writes, secrets, credentials or release permissions.
