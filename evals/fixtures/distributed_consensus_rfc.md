# Distributed Consensus RFC (Internal v2.4)

## 1. Scope & Deployment Assumptions

This RFC defines the leader-election and heartbeat parameters for VoxScholar's internal intra-rack metadata cluster. All nodes are assumed to communicate over a single-datacenter 25 Gbps LAN with typical round-trip broadcast latency below 1 ms.

## 2. Heartbeat Interval & Quorum Rules

The elected leader MUST broadcast `AppendEntries` heartbeat RPCs every 15 ms during idle periods. A cluster requires a strict majority quorum of `(N / 2) + 1` nodes to commit log entries.

## 3. Leader Election Timeout Bounds

For intra-rack deployments, randomized election timeouts MUST fall between 50 ms and 100 ms. Keeping the lower bound at 50 ms bounds failover recovery time under 150 ms in sub-millisecond datacenter networks.

## 4. Log Compaction Threshold

Snapshots MUST be triggered automatically once the uncommitted or uncompacted WAL segment exceeds 128 MB or 50,000 log entries, whichever occurs first.
