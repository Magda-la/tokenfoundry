---
type: Contract
title: Receipt v1
description: Exchange costs without transferring invoice amounts.
---

# Receipt v1

One line per job: `v1 ID VERDICT BASE ACTUAL ATTEMPTS`. Use UTF-8, ASCII whitespace, no header. ID is unique within the batch, 1–64 ASCII letters, digits, underscores or hyphens. VERDICT is `pass` or `review`. BASE and ACTUAL are unsigned 64-bit decimal integers in one agreed cost unit. ATTEMPTS is 1–4. A batch is non-empty and at most 1 MiB on input. No currency conversion.

A pass is a result under a particular check, not proof that the source facts were correct. Receipts are unsigned. Reconcile IDs to an independently fixed manifest before relying on totals. Never put personal data into IDs.

Related: [Invoice balance check](verification.md)
