"""Backend operations for fixed steps described by FixedStepIntegrator.

Custom methods bind through soromox.IntegrationMethod. The shared driver
evaluates the coupled rates and delegates trial updates, commit and rollout
to this backend.
"""
