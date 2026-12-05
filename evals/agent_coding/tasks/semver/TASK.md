# Semantic version ordering

Implement `semver.py` following Semantic Versioning 2.0.0 precedence rules:

- `parse(s)` validates a version string `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]` and returns any representation you like. A leading `v` is not allowed. Numeric identifiers (MAJOR, MINOR, PATCH and numeric prerelease identifiers) must not have leading zeros. Identifiers must be non-empty and use only `[0-9A-Za-z-]`. An invalid string raises `ValueError`.
- `compare(a, b)` takes two version strings and returns `-1`, `0` or `1` by precedence. Build metadata is ignored. A prerelease version is lower than the same version without a prerelease. Prerelease identifiers are compared left to right: numeric identifiers numerically, alphanumeric ones in ASCII order, and numeric identifiers are always lower than alphanumeric ones. If all compared identifiers are equal, the shorter list is lower.
- `sort_versions(versions)` returns a new list sorted by precedence, lowest first. It is stable: versions with equal precedence keep their input order.
