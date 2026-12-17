# B2 error analysis: which desks get mixed up, and why

**Model:** `b1_balanced_weights`, the B1 winner, on the 4,000-complaint held-out split.
**Sources:** pair counts come from `outputs/b2_summary.json`, and the sampled complaints from `outputs/b2_confused_samples.csv`. Each pair below shows 5 randomly picked misrouted complaints (seed 42).

## Pair 1: Credit reporting ↔ Debt collection (198 misroutes)
| Complaint | True desk | Model said | What the complaint is about |
|---|---|---|---|
| 7491596 | Debt collection | Credit reporting | A rent-recovery debt that isn't theirs is showing on their Experian report. |
| 8482476 | Credit reporting | Debt collection | "Derogatory debt entries on my credit report", disputed before. |
| 8500916 | Credit reporting | Debt collection | An unknown collection account of $1,300 on their consumer report. |
| 8124367 | Debt collection | Credit reporting | Disputed accounts that "your bureau continues to report as verified". |
| 7936543 | Credit reporting | Debt collection | "This account is not mine… remove this fraudulent account from my credit report." |

**Cause:** these complaints all tell the same story: a collection debt that isn't mine is on my credit report. Whether it belongs to Credit reporting or Debt collection depends only on whether the customer is blaming the bureau or the collector, and both use the same words: "collection", "report", "dispute", "not mine".

## Pair 2: Cards ↔ Credit reporting (94 misroutes)
| Complaint | True desk | Model said | What the complaint is about |
|---|---|---|---|
| 8610493 | Cards | Credit reporting | Asks for a re-investigation of late payments that are still on the credit report. |
| 7893901 | Credit reporting | Cards | A Discover secured card was charged off after an injury. |
| 7912880 | Credit reporting | Cards | A Target RedCard payment was reversed and the bill was missed. |
| 8617301 | Credit reporting | Cards | A TomoCredit "scam" with a request for an investigation. |
| 7909685 | Credit reporting | Cards | A returned payment on a credit card and the account was closed. |

**Cause:** many of these complaints are about a credit card but end with the damage it did to the customer's credit report. The CFPB label follows whichever product the customer ticked when filing, not the main problem. So the same story, "my card payment went wrong and now my report shows it late", appears under both labels.

## Pair 3: Bank and transfers ↔ Cards (63 misroutes)
| Complaint | True desk | Model said | What the complaint is about |
|---|---|---|---|
| 7588470 | Cards | Bank and transfers | A Chime account was opened in their name (fraud). |
| 8508598 | Bank and transfers | Cards | A Bank of America card autopay broke when the checking account was closed. |
| 8111606 | Cards | Bank and transfers | Bank of America keeps denying claims and holding funds. |
| 7543245 | Cards | Bank and transfers | Fraudsters got into a TD Bank account and overdrew it. |
| 7576105 | Bank and transfers | Cards | A fraudulent $710 charge on a business account after a card went missing. |

**Cause:** these are mostly fraud complaints where a debit card and a bank account are two parts of one problem. The complaints name a bank (Bank of America, TD, Chime) rather than a product, so the words don't show whether the card or the account is the issue.

## Grouped re-split: was the first split too easy?
- **What I changed:** in the first (stratified) split, 940 of the 4,000 test complaints (23.5%) start with the same 60 characters as a training complaint. Many of these are copy-paste template letters. I re-split so that every complaint sharing an opening sits on the same side, which left 0 shared openings.

| Split | Accuracy | Macro-F1 |
|---|---|---|
| Stratified (first split) | 0.856 | 0.765 |
| Grouped by first 60 characters | 0.877 | 0.762 |

- **What it shows:** macro-F1, the fair measure here, barely moved (−0.003). The template letters were not making the first split look better than it really is. The model learns from the words in the complaint, not by memorising letters it has seen before.
- **Why accuracy rose:** the grouped test set isn't stratified, so its desk mix changed. It is 64.0% Credit reporting (2,806 of 4,387 complaints) against 60.4% before, and Credit reporting is the biggest and easiest desk. More easy complaints push accuracy up without the model getting any better. That is the same trap as the "always pick Credit reporting" baseline, and it's why I judge by macro-F1.
