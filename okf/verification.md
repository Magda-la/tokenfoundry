---
type: Specification
title: Invoice balance check
description: Replay a bounded sequence of proposed balances.
---

# Invoice balance check

Input: `ID BASE TOTAL PAID LIMIT COST GUESS [COST GUESS ...]`. TOTAL, PAID and GUESS use the same invoice minor unit. BASE, LIMIT and COST use a separate consistent cost unit. All numeric fields are unsigned decimal u64. Supply one to four pairs.

The trusted reference is TOTAL less PAID, not a model judgement. Overpayment is outside this contract. Stop on the first exact match and count every cost through it. Subsequent attempts, overflow, duplicates or a breached limit invalidate the whole batch. With no match emit `review`. Exit 2 means discard the batch. This is retrospective, not a live spend control.

For deterministic inputs, compute the answer directly in production. This fixture tests replay semantics, not the need for inference.

Related: [Runtime boundary](architecture.md)
