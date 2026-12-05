---
title: Configure Fixture Probes
content_type: task
weight: 30
---

<!-- overview -->

This page shows how to configure liveness probes for a fixture container.

## Liveness probe timing

The `periodSeconds` field tells the kubelet to run the liveness probe every 7 seconds in this fixture.
The `timeoutSeconds` field of a fixture probe defaults to 2 seconds.

## Long section

Paragraph one of a long section about probe tuning, written to be split into parts by the chunker so that the part numbering can be tested without a real page.

Paragraph two of the long section keeps talking about probe tuning, thresholds, failure counts and how slow containers should get a startup probe first.

Paragraph three of the long section closes the topic with a note that probes run inside the kubelet and never inside the container image itself.
