# Changelog

All notable changes to this project will be documented in this file.

---

## [0.9.12] - 2026-12-22

Covers everything since 0.9.0. The version that introduced each change is in brackets.

### Changed
- Categorical drift (PSI) is reported only when it exceeds both the 0.2 threshold and the level expected from sampling noise, so small samples and features with many categories raise fewer false alarms (0.9.11)
- Categories present in only one dataset no longer inflate the PSI value (0.9.11)
- Faster validation, especially for numeric arrays, and faster package import (0.9.10)

### Fixed
- Numeric features with few distinct values are no longer flagged as type mismatches (0.9.11)
- Features declared as categorical are no longer flagged as type mismatches (0.9.11)
- Example values in unseen category messages always appear in the same order (0.9.10)

## [0.9.0] - 2026-08-31

### Added
- Rename `has_critical()` to `has_critical_issues()`

## [0.8.0] - 2026-05-30

### Added
- Add `highest_severity()`, `has_critical()`, and `is_clean()` methods to `Report`
- Add schema inference convenience function
- Add 1d feature value array validation
- Expose version through `__version__` dunder

## [0.7.0] - 2026-05-15

### Added
- Modification of public api to `validate()` instead of `run_checks()`
- Deterministic sorting of detected issues in report

## [0.6.0] - 2026-05-11

### Added
- Scoring functionality exposed as Report.score()
- Improved and unified feature type inference
- Input validation for strict structure and type checks of input args

## [0.5.0] - 2026-05-07

### Added
- FeatureType enum exposed to the user to replace Literal
- Drop support for python 3.10
- Range value check for numeric features

## [0.4.0] - 2026-05-05

### Added
- Type checks based on schema and actual values found

## [0.3.0] - 2026-05-02

### Added
- Variance drift check for numeric features
- Unseen value check for categorical features
- Small scale performance testing (memory and time)

## [0.2.0] - 2026-04-30

### Added
- Standardized message format
- Citation functionality
- Introspection function for available checks
- Categorical missing value check

## [0.1.0] - 2026-04-29

### Added
- Initial public release
- KS test for numeric drift detection
- PSI for categorical drift detection
- Missing value checks for numeric features
- Schema validation and dataset mismatching system
- Structured `Issue` and `Report` outputs
