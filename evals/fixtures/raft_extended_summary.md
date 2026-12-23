# In Search of an Understandable Consensus Algorithm (Raft Extended Summary)

## 1. Overview

Raft decomposes consensus into leader election, log replication, and safety. It is designed to remain understandable while achieving fault tolerance equivalent to Multi-Paxos.

## 2. Timing Requirements & Election Timeouts

Raft requires the timing inequality `broadcastTime << electionTimeout << MTBF`. Because typical broadcast time ranges from 0.5 ms to 20 ms depending on storage technology and network topology, election timeouts MUST be chosen between 150 ms and 300 ms to prevent frequent split votes and unnecessary leader churn.

## 3. Leader Completeness & Heartbeats

To keep followers from starting premature elections, leaders send periodic heartbeats with an interval significantly smaller than the election timeout—typically around 1/5 to 1/10 of the lower bound (15 ms to 30 ms).

## 4. Cluster Membership Changes

Joint consensus (`C_old,new`) guarantees that two disjoint majorities cannot simultaneously elect different leaders during configuration transitions.
