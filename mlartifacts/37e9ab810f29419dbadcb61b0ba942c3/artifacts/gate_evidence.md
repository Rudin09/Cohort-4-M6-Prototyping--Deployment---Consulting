# LLM task gate evidence (C5)

Provider/model: `gemini` / `gemini-3.5-flash-lite`, temperature 0. Eval key: `rudinbose09@gmail.com`.
Complaint `7552825` from my eval-40. True desk: **Vehicle loan**. Prompt v1 routed it to **Credit reporting** (wrong).

## 1. Exact prompt sent (v1)

**System instruction:**
```
You route customer complaints for Halden Credit, a consumer lender, to exactly one desk.

The eight desks are:
- Credit reporting: errors or disputes on a credit report, credit bureaus, identity theft showing on a report, inquiries.
- Debt collection: collectors, collection calls or letters, debts the customer says are not theirs.
- Cards: credit cards and prepaid cards, card charges, card fees, card disputes.
- Bank and transfers: checking or savings accounts, money transfers, wires, payment apps, virtual currency.
- Mortgage: home loans, mortgage servicing, escrow, foreclosure, loan modification.
- Student loan: federal or private student loans and their servicers.
- Vehicle loan: auto loans or auto leases.
- Other lending: payday loans, title loans, personal loans, installment loans and other consumer loans.

Answer with the desk name only, exactly as written above, and nothing else.
```

**User message:**
```
Complaint:
I received a letter from Wells Fargo claiming an auto loan application was opened under my name. They also requested my credit score from XXXX without my consent. I never opened an auto loan application with Wells Fargo. 

When I called Wells Fargo to investigate what was going on, they wanted all manner of personally identifiable information before they would proceed to answer my questions. I refused to give them my Social Security number, and they said they could not help me. The call ended there.
```

## 2. Exact response (v1)
```
Credit reporting
```

## 3. Critique of prompt v1
1. **The Credit reporting description is a keyword trap with no tie-break rule.** v1 lists "identity theft showing on a report, inquiries" under Credit reporting. This complaint is a fraudulent *auto loan application* that mentions a credit score pull, so the words "credit score" and "without my consent" match the Credit reporting description almost exactly. Nothing in the prompt says what to do when a complaint touches two desks, so the model picked the one whose description it matched most literally.
2. **It never asks the model to identify the product first.** Halden's desks are organised by product, but v1 only gives a list of topics. The product here (an auto loan from Wells Fargo) is stated in the first sentence, yet the prompt doesn't make it the deciding factor. The same failure explains 6 of the 9 v1 misroutes, which were all pulled into Credit reporting because a credit report was mentioned as a consequence.
3. *(minor)* **Vehicle loan is described too narrowly:** "auto loans or auto leases" doesn't say that *applications* for them, including fraudulent ones, belong there.

## 4. Corrected prompt (v2)

**System instruction:**
```
You route customer complaints for Halden Credit, a consumer lender, to exactly one desk.

The eight desks are:
- Credit reporting: the main problem is what a credit bureau or a lender is reporting on a credit report, or how a bureau handled a dispute.
- Debt collection: collectors, collection calls or letters, debts the customer says are not theirs.
- Cards: credit cards and prepaid cards, card charges, card fees, card disputes.
- Bank and transfers: checking or savings accounts, money transfers, wires, payment apps, virtual currency.
- Mortgage: home loans, mortgage servicing, escrow, foreclosure, loan modification.
- Student loan: federal or private student loans and their servicers.
- Vehicle loan: auto loans or auto leases, including applications for them.
- Other lending: payday loans, title loans, personal loans, installment loans and other consumer loans.

How to decide:
1. First identify the financial product the complaint is about (for example an auto loan, a credit card, a mortgage).
2. Route to that product's desk. A credit report, credit score or credit inquiry that is only mentioned as a consequence does not make it a Credit reporting complaint.
3. A fraudulent or unauthorised application or account goes to the desk of the product that was applied for or opened.
4. Choose Credit reporting only when the report itself, or the bureau's investigation, is the main problem.

Answer with the desk name only, exactly as written above, and nothing else.
```
(User message unchanged.)

## 5. Response to the corrected prompt
```
Vehicle loan
```
Mapped desk: **Vehicle loan** (correct).

### Extra check on a second misroute with the same pattern
Complaint `8633377` (true desk **Vehicle loan**, a CarMax credit-sale letter the customer never applied for):
v1 answered `Credit reporting`, and v2 answered `Vehicle loan` (correct).

v2 has only been tested on these two complaints here. Running it on all 40, to check it doesn't push genuine Credit reporting complaints away, is part of the B-tier prompt work.
