---
reviewers:
- fixture-reviewer
title: Pod Basics
content_type: concept
weight: 10
---

<!-- overview -->

A fixture Pod groups one or more containers that share storage and a network identity.
{{< glossary_tooltip text="Pods" term_id="pod" >}} are the smallest deployable units in this fixture.

<!-- body -->

## Restart policy {#restart-policy-field}

The `restartPolicy` field of a fixture Pod accepts Always, OnFailure and Never.
If you leave the field out, the fixture default restart policy is Always.

## Termination

When a fixture Pod is deleted, it gets a grace period of 45 seconds before the kubelet sends KILL.
Read [Pod termination](/docs/concepts/workloads/pods/pod-termination/) for the details.

```shell
# this line is a comment inside a code block, not a heading
kubectl delete pod example --grace-period=45
```

## Examples

The first example section.

## Examples

The second example section has the same heading text, so its anchor gets a suffix.

## What's next?

* Learn about [Services](/docs/concepts/services-networking/service-types/).
