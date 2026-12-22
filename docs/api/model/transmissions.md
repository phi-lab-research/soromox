# Transmissions

The [transmission guide](../../user-guide/modeling/transmissions.md) shows how
a tendon, a pushrod and a pressure chamber can follow the same route.

## Joint drives

::: soromox.model.JointEffort

::: soromox.model.FixedTransmission

## Tendons and pushrods

Use the default tension mode for a tendon and `mode="compression"` for a pushrod.

::: soromox.model.ThreadlikeTransmission

## Pressure chambers

::: soromox.model.Chamber

## Routing

::: soromox.model.Route

::: soromox.model.Span

A custom profile specifies offsets. A custom constraint specifies where a
route may pass. Both use [component schemas and fields](specifications.md#component-schemas-and-fields).

::: soromox.model.routing

## Guides, wraps and spools

::: soromox.model.Guide

::: soromox.model.Cylinder

::: soromox.model.CylinderWrap

::: soromox.model.Spool

## Branches

::: soromox.model.Branch

::: soromox.model.BranchedRoute

## Friction

::: soromox.model.Capstan

::: soromox.model.Attenuation
