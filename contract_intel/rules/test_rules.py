"""Run: python rules/test_rules.py   (from contract_intel/). Expected ratings are written from the rule design, not tuned to output."""
import json, sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from rules import assess_clause, missing_clauses

# (document, text snippet that identifies the clause, expected rating)
EXPECT = [
 ("tenancy", "may increase the rent", "Warning"), ("tenancy", "shall be forfeited in full", "Warning"),
 ("tenancy", "satisfied with the condition", "Warning"), ("tenancy", "residential purposes only", "Safe"),
 ("tenancy", "liable for all damage", "Critical"), ("tenancy", "Structural repairs", "Safe"),
 ("tenancy", "seven days' notice without assigning", "Critical"), ("tenancy", "re-enter the premises", "Critical"),
 ("tenancy", "electricity, gas, water", "Safe"), ("tenancy", "sole arbitrator appointed by the Landlord", "Critical"),
 ("tenancy", "laws of Pakistan", "Safe"), ("tenancy", "All notices", "Safe"), ("tenancy", "entire agreement", "Safe"),
 ("employment", "Senior Software Engineer", "Safe"), ("employment", "monthly gross salary", "Safe"), ("employment", "revise or withdraw any allowance", "Warning"),
 ("employment", "probationary period", "Warning"), ("employment", "keep confidential", "Safe"),
 ("employment", "owned exclusively by the Company", "Safe"), ("employment", "For five years after", "Critical"),
 ("employment", "liquidated damages", "Critical"), ("employment", "without notice and without giving", "Critical"),
 ("employment", "may amend any term", "Warning"), ("employment", "arbitration in London", "Critical"),
 ("employment", "laws of England", "Warning"), ("employment", "remaining provisions", "Safe"),
 ("supply", "Buyer's warehouse", "Safe"), ("supply", "ninety days of receipt", "Warning"),
 ("supply", "reject any goods", "Safe"), ("supply", "indemnify and hold harmless", "Critical"),
 ("supply", "Supplier's liability shall be unlimited", "Critical"), ("supply", "shall not supply the same or similar", "Critical"),
 ("supply", "renew automatically", "Warning"), ("supply", "may terminate this Agreement at any time on seven days", "Critical"),
 ("supply", "events beyond its reasonable control", "Safe"), ("supply", "within three months of the cause", "Critical"),
 ("supply", "confidential information secret", "Safe"), ("supply", "courts at Islamabad", "Safe"),
]
# negative snippets that must NOT fire anything
NEG = ["The Receiving Party shall not disclose the Confidential Information to any third party.",
       "This Agreement shall be governed by the laws of the Islamic Republic of Pakistan.",
       "Either party may terminate this Agreement for material breach after thirty days' written notice if the breach is not cured.",
       "The liability of each party shall not exceed the fees paid in the preceding twelve months.",
       "Any amendment must be in writing and signed by both parties."]
bad = 0
for doc, snip, exp in EXPECT:
    r = json.load(open(f"data/clauses/sample_{doc}.json"))
    hits = [c for c in r["clauses"] if snip.lower() in c["text"].lower()]
    if not hits: print("NOT FOUND", doc, snip); bad += 1; continue
    got = assess_clause(hits[0]["text"], hits[0]["heading"])
    ok = got["rating"] == exp
    bad += not ok
    print(("ok  " if ok else "FAIL"), f"{doc:10s} exp={exp:8s} got={got['rating']:8s} {[f['rule'] for f in got['fired']]} | {snip}")
for s in NEG:
    got = assess_clause(s)
    ok = got["rating"] == "Safe"; bad += not ok
    print(("ok  " if ok else "FAIL"), "negative:", got["rating"], [f["rule"] for f in got["fired"]], "|", s[:60])

DOMAIN_CASES = [
    ("Late Payment", "The Tenant shall pay a fine of Rs. 2,000 for every day of delay.", "", "Critical", "penalty_or_forfeiture"),
    ("Work", "The Domestic Worker shall do cleaning and care for children.", "Domestic Worker, aged 13 years.", "Critical", "minor_worker"),
    ("Advance", "The worker shall not leave employment until the advance is adjusted from wages.", "", "Critical", "advance_tied_to_work"),
    ("Residence", "The Domestic Worker shall not leave the house without the Employer's permission.", "", "Critical", "worker_control_or_education"),
    ("Hours", "The worker shall be available for work at all times.", "", "Critical", "worker_control_or_education"),
    ("Education", "No time for school or education shall be given during the term.", "Domestic Worker, aged 13 years.", "Critical", "worker_control_or_education"),
    ("Final Settlement", "The Employee's final salary shall be withheld for six months after resignation.", "", "Warning", "delayed_or_withheld_wages"),
    ("Wages", "The monthly wage shall be Rs. 8,000, paid directly to her father every six months.", "", "Warning", "delayed_or_withheld_wages"),
    ("Breakage", "The cost of any item broken or damaged by the worker shall be deducted from her wages.", "", "Warning", "damage_deduction_from_wages"),
    ("Working Hours", "The Employee shall work additional hours whenever required without any extra payment.", "", "Warning", "unpaid_overtime"),
    ("Interest", "The Borrower shall pay interest at the rate of 5% per month on the loan amount.", "", "Warning", "monthly_loan_interest"),
    ("Appointment", "The Company appoints the Distributor as its exclusive distributor in the Territory.", "", "Warning", "exclusive_appointment"),
    ("Security", "The Lender may sell the house himself without going to any court.", "", "Critical", "sale_of_security_without_court"),
    ("Profit and Loss", "The Third Partner shall share profits but bear no losses.", "Third Partner, aged 16 years.", "Critical", "minor_full_partner"),
    ("Third Partner", "Mr. Hamza Rauf, aged 16 years (Third Partner).", "", "Critical", "minor_full_partner"),
    ("Expulsion", "The First Partner may expel any other partner without giving any reason.", "", "Critical", "partner_expulsion_without_safeguards"),
    ("Hidden Defects", "The Buyer waives all rights to any claim, even if the Seller knowingly hid accident history.", "", "Critical", "waiver_of_fraud_claims"),
    ("Speculation", "No actual wheat need be delivered; the parties shall pay the difference between contract price and market price.", "", "Critical", "price_settlement_without_delivery"),
    ("Possession", "The Donee shall get possession only after the death of the Donor.", "", "Critical", "hiba_possession_deferred"),
    ("Condition", "The Donee shall not sell or mortgage the house at any time.", "", "Warning", "absolute_gift_transfer_restriction"),
    ("Revocation", "The Donor keeps the right to cancel this gift at any time.", "", "Warning", "unrestricted_gift_revocation"),
    ("Default by Seller", "The Purchaser shall have no other right, including any right to file a suit for specific performance.", "", "Critical", "restricts_legal_proceedings"),
    ("Waiver", "The Borrower waives his right to challenge this agreement in any court of law.", "", "Critical", "restricts_legal_proceedings"),
    ("After Termination", "For five years after termination, the Distributor shall not sell any pharmaceutical products anywhere in Pakistan.", "", "Critical", "restraint_of_trade"),
]
for heading, text, context, expected, expected_rule in DOMAIN_CASES:
    got = assess_clause(text, heading, context)
    rules = [f["rule"] for f in got["fired"]]
    ok = got["rating"] == expected and expected_rule in rules
    if expected_rule == "exclusive_appointment":
        rule = next(f for f in got["fired"] if f["rule"] == expected_rule)
        ok = ok and not rule["statute"]
    bad += not ok
    print(("ok  " if ok else "FAIL"), f"domain exp={expected:8s} got={got['rating']:8s} {rules} | {heading}")

for s in (
    "The Distributor shall not sell competing products outside the Territory during the term.",
    "During the term, the Distributor shall not distribute competing products in the Territory.",
    "The Donee shall receive the gift immediately and may transfer the house.",
):
    got = assess_clause(s)
    ok = got["rating"] == "Safe"; bad += not ok
    print(("ok  " if ok else "FAIL"), "domain negative:", got["rating"], [f["rule"] for f in got["fired"]], "|", s[:60])

for d in ("tenancy", "employment", "supply"):
    print(d, "missing:", missing_clauses(json.load(open(f"data/clauses/sample_{d}.json"))["clauses"]))
print("\nFAILURES:", bad)
