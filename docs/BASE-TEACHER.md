# BASE parser teacher

> Superseded 2026-12-15: merged into shipped lexicon; see docs/LEXICON-TYPO-PHASE.md. Numbers below are the candidate measurement.

Owner-authorized extraction from BASE `LocalNlpDictionary.kt` (156 items, 148 mapped entries; ambiguous variants dropped: 1; skipped no-schema-fit: {'Food & Dining/Bakery & Snacks': 1, 'Food & Dining/Drinks & Beverages': 3, 'Debt/Receivable/Receivable': 2, 'Debt/Payable/Payable': 1}). Candidate: `lexicon/base_teacher_lexicon.json`. Selective override conf<0.85 only; model intent unchanged; parser remains amount/date guardrail.

```json
{
 "novel_probe": {
  "n": 189,
  "existing_lexicon": {
   "n": 189,
   "model": 77,
   "hybrid": 79,
   "overrides": 2,
   "fix": 2,
   "break_": 0,
   "model_acc": 0.4074,
   "hybrid_acc": 0.418
  },
  "merged": {
   "n": 189,
   "model": 77,
   "hybrid": 161,
   "overrides": 85,
   "fix": 85,
   "break_": 0,
   "model_acc": 0.4074,
   "hybrid_acc": 0.8519
  }
 },
 "base_items": 156,
 "base_entries_mapped": 148,
 "skipped": {
  "Food & Dining/Bakery & Snacks": 1,
  "Food & Dining/Drinks & Beverages": 3,
  "Debt/Receivable/Receivable": 2,
  "Debt/Payable/Payable": 1
 },
 "ambiguous_variants_dropped": 1,
 "existing_entries": 177,
 "dev_personal": {
  "existing_lexicon": {
   "n": 3600,
   "model": 3302,
   "hybrid": 3318,
   "overrides": 33,
   "fix": 33,
   "break_": 0,
   "model_acc": 0.9172,
   "hybrid_acc": 0.9217
  },
  "base_teacher": {
   "n": 3600,
   "model": 3302,
   "hybrid": 3306,
   "overrides": 14,
   "fix": 9,
   "break_": 4,
   "model_acc": 0.9172,
   "hybrid_acc": 0.9183
  },
  "merged": {
   "n": 3600,
   "model": 3302,
   "hybrid": 3318,
   "overrides": 34,
   "fix": 34,
   "break_": 0,
   "model_acc": 0.9172,
   "hybrid_acc": 0.9217
  }
 },
 "base_golden": {
  "n": 18,
  "existing_lexicon": {
   "n": 18,
   "model": 16,
   "hybrid": 16,
   "overrides": 0,
   "fix": 0,
   "break_": 0,
   "model_acc": 0.8889,
   "hybrid_acc": 0.8889
  },
  "merged": {
   "n": 18,
   "model": 16,
   "hybrid": 16,
   "overrides": 0,
   "fix": 0,
   "break_": 0,
   "model_acc": 0.8889,
   "hybrid_acc": 0.8889
  }
 }
}
```
