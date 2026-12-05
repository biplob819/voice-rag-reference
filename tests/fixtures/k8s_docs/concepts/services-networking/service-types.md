---
title: "Service Types"
content_type: concept
description: >
  The types of fixture Service and when to use each.
weight: 20
---

<!-- overview -->

A fixture Service gives a set of Pods one stable address.

## ClusterIP

ClusterIP is the default Service type in the fixture cluster. The address is reachable only from inside the cluster.

## NodePort {#type-nodeport}

For a NodePort Service, the fixture control plane picks a port from the range 31000-31999 unless you set one.
Every node proxies that same port into the Service.

{{< note >}}
A NodePort is opened on every node, so check your firewall rules.
{{< /note >}}

## {{% heading "whatsnext" %}} 

Read about fixture Ingress next.

##  

A section whose heading is empty after cleaning.
