# Changelog

All notable project changes will be documented here. Version numbers describe repository milestones, not controller performance.

## [Unreleased] — proposed v0.1.0

### Added
- Five foundational control examples and one generic MuJoCo example.
- Independent Unitree Go2 platform with 29 learning scripts covering model analysis, fixed-base control, standing, gait and SRBM validation.
- Project validation and GitHub preparation utilities.
- English and Chinese README files and a learning roadmap.

### Changed
- Reorganized 35 learning scripts into a platform-oriented directory structure.
- Migrated model references to repository-relative paths.
- Expanded ignore rules for local development files and generated outputs.

### Verified — 2026-12-25
- Migration completed with 35/35 matched scripts and zero reported blockers; original source retained.
- Validation: 130 checks, 128 PASS, 2 WARN, 0 FAIL.
- All 35 scripts passed syntax compilation; single-joint and Go2 models initialized successfully.
- Ignore configuration subsequently updated; no fresh validation result recorded.

### Pending
- Runtime smoke tests and controller performance benchmarks.
- Project license selection and third-party redistribution review.
- Initial GitHub publication and version tag.
- Desired wrench, contact force distribution and friction-constrained control.

No public release, hardware deployment, or completed MPC/WBC/RL implementation is claimed.
