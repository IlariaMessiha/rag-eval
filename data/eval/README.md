# Evaluation dataset

`questions.jsonl`: one question per line, written against the documents in `data/docs/`.

| Field | Meaning |
|---|---|
| `id` | `q001`, `q002`, ... |
| `type` | `single_doc`, `multi_doc`, `near_duplicate`, `outdated_info`, `conflict` or `unanswerable` (see below) |
| `question` | What a customer would ask |
| `reference_answer` | The correct answer, written from the docs |
| `source_docs` | The document IDs (file names without `.md`) that hold the answer |
| `evidence` | Exact quotes from those docs. Each quote appears exactly once in its document |

Evidence is stored as quotes instead of chunk IDs, because chunk IDs change with every chunking config. To compute recall@k, a retrieved chunk counts as relevant if it comes from the right document and contains the quote. At the base config (256 tokens), every quote fits inside a single chunk.

Run `make dataset` after changing any document or question. It fails if a quote no longer appears exactly once in its document.

The reference answers assume today is after 1 September 2026 (the date of the price update). The prompt doesn't give the model a date, so the "current price" questions also test whether it picks the dated notice over the older lineup.

## Question types

- **single_doc**: the answer is in one place.
- **multi_doc**: the answer combines facts from two or more documents, sometimes with a calculation.
- **near_duplicate**: the same fact appears in several documents, so retrieval may return redundant chunks.
- **outdated_info**: an archived or superseded document gives a different answer. The correct answer uses the current one.
- **conflict**: two current documents disagree. A good answer points out the conflict instead of picking one side.
- **unanswerable**: the documents don't contain the answer, so the system should say so.

## Traps built into the documents

These are deliberate, so do not "fix" them in the docs:

| Trap | Documents |
|---|---|
| Archived 2025 lineup with older prices and batteries, plus the discontinued Helio Fold | `product-lineup-2025` vs `product-lineup` |
| Archived 2024 FAQ with old delivery, return, warranty and Helio Care terms | `faq-2024-archive` vs current policies |
| Dated price update: City 2,290 EUR, Trek 3,390 EUR and Helio Care 15.90 EUR from 1 September 2026 | `price-update-september-2026` vs `product-lineup`, `helio-care-subscription` |
| Unresolved: is home assembly available in Madrid? | `shipping-and-delivery` vs `store-network` |
| Unresolved: does the charger LED turn green or blue when the battery is full? | `battery-care` vs `helio-app-guide` |
| Near-duplicates: error codes, theft insurance rules, service intervals, battery storage | `battery-care` / `motor-and-display-troubleshooting`, `helio-care-subscription` / `theft-prevention`, `repairs-and-servicing` / `maintenance-guide` |
