| Router | Accuracy | Macro-F1 | Misroutes / 1,000 (eval-40) | Misroutes / 1,000 (re-weighted to Halden mix) |
|---|---|---|---|---|
| Majority desk (always Credit reporting) | 0.125 | 0.028 | 875 | 396 |
| Classical (TF-IDF + LR, C2 baseline) | 0.625 | 0.621 | 375 | 110 |
| LLM (gemini-3.5-flash-lite, prompt v1) | 0.775 | 0.786 | 225 | 84 |

Classical on the 4,000-row held-out split for reference: accuracy 0.869, macro-F1 0.7432, 131 misroutes / 1,000.

Per-desk recall on eval-40 (5 complaints each):

| Desk | Majority desk (always Credit reporting) | Classical (TF-IDF + LR, C2 baseline) | LLM (gemini-3.5-flash-lite, prompt v1) |
|---|---|---|---|
| Credit reporting | 1.0 | 1.0 | 1.0 |
| Debt collection | 0.0 | 0.8 | 0.8 |
| Cards | 0.0 | 0.6 | 0.6 |
| Bank and transfers | 0.0 | 1.0 | 1.0 |
| Mortgage | 0.0 | 0.6 | 0.8 |
| Student loan | 0.0 | 0.6 | 0.8 |
| Vehicle loan | 0.0 | 0.2 | 0.6 |
| Other lending | 0.0 | 0.2 | 0.6 |