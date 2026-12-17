"""Prompt texts, versioned so every MLflow run names the exact prompt it used."""

ROUTER_V1 = """You route customer complaints for Halden Credit, a consumer lender, to exactly one desk.

The eight desks are:
- Credit reporting: errors or disputes on a credit report, credit bureaus, identity theft showing on a report, inquiries.
- Debt collection: collectors, collection calls or letters, debts the customer says are not theirs.
- Cards: credit cards and prepaid cards, card charges, card fees, card disputes.
- Bank and transfers: checking or savings accounts, money transfers, wires, payment apps, virtual currency.
- Mortgage: home loans, mortgage servicing, escrow, foreclosure, loan modification.
- Student loan: federal or private student loans and their servicers.
- Vehicle loan: auto loans or auto leases.
- Other lending: payday loans, title loans, personal loans, installment loans and other consumer loans.

Answer with the desk name only, exactly as written above, and nothing else."""

# v2 fixes the C5 gate weaknesses: (1) v1 listed "identity theft" and "inquiries" under
# Credit reporting with no tie-break, so any complaint mentioning a credit report or score
# was pulled there; (2) v1 never told the model to decide which product the complaint is
# about before picking a desk.
ROUTER_V2 = """You route customer complaints for Halden Credit, a consumer lender, to exactly one desk.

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

Answer with the desk name only, exactly as written above, and nothing else."""

# B3: same routing rules as v2, structured output.
ROUTER_JSON = ROUTER_V2.rsplit("\n\nAnswer with", 1)[0] + """

Return ONLY a JSON object, with no markdown and no other text, in exactly this form:
{"desk": "<one of the eight desk names, exactly as written>", "reply": "<one or two sentences acknowledging the complaint, without promising any outcome>", "needs_human": <true or false>}

Set needs_human to true when the complaint mentions fraud or identity theft, legal action, a vulnerable customer (for example elderly, disabled or in hardship), or when the right desk is unclear."""
