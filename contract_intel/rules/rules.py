"""Signal A: deterministic, Pakistan-oriented contract risk rules.
assess_clause(text, heading, context) -> {"rating": Safe|Warning|Critical, "fired": [{rule, rating, reason, act, statute, section_no, alternative}]}
Each rule fires on wording patterns, never on a predicted clause type."""
import re

SEV = {"Safe": 0, "Warning": 1, "Critical": 2}
ACT = "Contract Act 1872"
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10, "twelve": 12,
           "fourteen": 14, "fifteen": 15, "eighteen": 18, "twenty": 20, "thirty": 30, "forty-five": 45, "sixty": 60,
           "ninety": 90, "thirty-six": 36, "twenty-four": 24}
UNIT = {"day": 1, "days": 1, "week": 7, "weeks": 7, "month": 30, "months": 30, "year": 365, "years": 365}

def _n(s):
    s = s.lower().strip()
    return int(s) if s.isdigit() else WORDNUM.get(s)

def _days(num, unit):
    n = _n(num)
    return None if n is None or unit.lower() not in UNIT else n * UNIT[unit.lower()]

def _find_days(pattern, text):
    m = re.search(pattern, text)
    return _days(m.group(1), m.group(2)) if m else None

# ---------------------------------------------------------------- patterns
NONCOMP = re.compile(r"non-?compet|not (?:to )?compete|shall not (?:work for|be engaged|engage|carry on|advise|hold any interest|solicit|supply)|competitive (?:with|business)|competing business")
POST = re.compile(r"(?:after|following|upon|post)[ -](?:the )?(?:end|termination|expiry|cessation|resignation)|for (?:\w+|\d+) years? after|years? (?:after|following)|post-?termination")
POST_RESTRAINT = re.compile(
    r"(?:no|not)\s+(?:selling|sell|supply|work|deal)[^.]{0,120}(?:after|following|termination|years?|post[- ]termination)"
    r"|for [\w() ]+ years? after termination[^.]{0,120}(?:shall not|will not|may not) (?:sell|supply|work|deal)"
)
EXCL = re.compile(r"exclusive(?:ly)? (?:supplier|distributor|dealer|right)|sole and exclusive")
LIMIT_A = re.compile(r"(?:claim|action|suit|proceeding)s?[^.]{0,120}?(?:must|shall|may only)[^.]{0,40}?(?:commenced|brought|filed|made|raised|notified)[^.]{0,40}?within (\w+|\d+)(?: \(\d+\))? (days?|weeks?|months?|years?)")
LIMIT_B = re.compile(r"no (?:claim|action|suit|proceeding)[^.]{0,120}?(?:after|beyond) (\w+|\d+) (days?|weeks?|months?|years?)")
BARRED = re.compile(r"failing which[^.]{0,40}barred|time-?barred|shall be barred")
WAIVE = re.compile(r"waives? (?:(?:the|any|his|her|their|its) )?right to (?:approach|bring|go to|resort to|file|sue|challenge)[^.]{0,60}?(?:court|tribunal|authority)|exclud\w+ the jurisdiction of (?:any )?court")
NO_REMEDY = re.compile(r"no (?:other )?right[^.]{0,100}(?:suit|specific performance|court)|not entitled[^.]{0,100}(?:sue|file a suit|specific performance)")
LD = re.compile(r"liquidated damages|penalt(?:y|ies)")
FINE = re.compile(r"\bfine\b")
DAILY_FINE = re.compile(r"(?:fine[^;]{0,80}(?:every|per) day|(?:every|per) day[^;]{0,80}fine)")
FORFEIT = re.compile(r"forfeit")
SUM = re.compile(r"(?:pkr|rs\.?|rupees)\s?[\d,]+|\b\d[\d,]{3,}\b")
REGARDLESS = re.compile(r"regardless of|irrespective of|whether or not|whatever the reason|for any reason|without proof")
UNLIM = re.compile(r"unlimited|without (?:any )?(?:limit|cap)|no (?:limit|cap) on|whether or not (?:caused|due to)|(?:liable|responsible) for all[^.]{0,60}(?:damage|loss)")
INDEM = re.compile(r"indemnif|hold harmless")
CAP = re.compile(r"shall not exceed|not exceed|capped|limited to|maximum (?:aggregate )?liability|aggregate liability")
BROAD = re.compile(r"all claims|any and all|of any kind|arising out of or (?:in connection|connected)|all losses")
ONESIDE = re.compile(r"shall have no liability|no liability to|only the \w+")
TERM = re.compile(r"terminat|vacate|end (?:this|the) (?:agreement|employment|tenancy|contract)")
NOREASON = re.compile(r"without (?:any )?(?:notice|reason|cause)|without assigning|without giving (?:any )?(?:reason|notice)")
ASYM = re.compile(r"may terminate only|can terminate only|only after the end|must give [^.]{0,30}(?:days|months)")
MUTUAL = re.compile(r"either party|each party|both parties|any party")
ANYTIME = re.compile(r"at any time")
NOTICE = r"(\w+|\d+)(?: \(\d+\))? (days?|weeks?|months?)['\u2019]? (?:written |prior )?notice"
RENEW = re.compile(r"renew\w*[^.]{0,40}automatic|automatic\w*[^.]{0,30}renew")
UNILAT = re.compile(r"(?:may|reserves the right to|is entitled to|shall be entitled to) (?:\w+ ){0,2}(?:amend|vary|modify|change|revise|withdraw|alter|increase)[^.]{0,80}(?:at any time|sole discretion|unilateral|without (?:prior )?notice|giving notice|notifying)|(?:sole|absolute) discretion|decided by the \w+ alone|deemed (?:acceptance|accepted)")
FOREIGN_LAW = re.compile(r"governed by (?:and construed in accordance with )?the laws? of (?!pakistan|the islamic republic of pakistan)([a-z ]{3,30})")
FOREIGN_SEAT = re.compile(r"arbitration (?:in|at|seated in) (?!islamabad|lahore|karachi|peshawar|quetta|rawalpindi|pakistan)([a-z]{3,20})")
ARB_ONE = re.compile(r"(?:arbitrator|tribunal)[^.]{0,40}appointed by the (?!parties|both)")
SETOFF = re.compile(r"set[- ]?off")
PAYDAYS = re.compile(r"within (\w+|\d+) (days?) of (?:receipt|invoice|delivery)")
SELFHELP = re.compile(r"re-?enter[^.]{0,80}(?:without|no) recourse|remove[^.]{0,60}belongings[^.]{0,40}without|without recourse to any court")
MINOR_AGE = re.compile(r"\b(?:aged\s+1[0-7]\s+years?|1[0-7][- ]year[- ]old|minor)\b")
BOND_RETENTION = re.compile(r"(?:shall not|cannot|may not) leave[^.]{0,100}(?:until|unless)[^.]{0,100}(?:advance|debt|loan)[^.]{0,100}(?:wage|repay|adjust)")
WORKER_CONTROL = re.compile(r"shall not leave[^.]{0,80}without[^.]{0,40}permission|available for work at all times|no time for (?:school|education)")
WAGE_DELAY = re.compile(r"(?:salary|wages?)[^;]{0,100}(?:withheld|held back)[^;]{0,60}(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) months?|wages?[^;]{0,120}paid[^;]{0,60}every six months")
WAGE_DAMAGE = re.compile(r"(?:breakage|damage)[^.]{0,100}deduct\w*[^.]{0,40}wages?|deduct\w*[^.]{0,60}wages?[^.]{0,60}(?:breakage|damage)")
UNPAID_OVERTIME = re.compile(r"(?:additional|extra|overtime) hours?[^.]{0,80}without (?:any )?(?:extra )?payment|unpaid overtime")
MONTHLY_INTEREST = re.compile(r"interest[^.]{0,80}\b\d+(?:\.\d+)?\s*%[^.]{0,30}\b(?:per month|monthly)\b")
PROPERTY_SALE_NO_COURT = re.compile(r"may sell (?:the )?(?:house|property|security) [^.]{0,50}(?:without going to|without approval of) any court")
PARTNER_EXPULSION = re.compile(r"expel[^.]{0,100}partner[^.]{0,60}without giving (?:any )?reason")
FRAUD_WAIVER = re.compile(r"waiv\w*[^.]{0,100}(?:claim|right)[^.]{0,100}(?:knowingly|fraud|hid|concealed|tampered)")
WAGER_NO_DELIVERY = re.compile(r"no actual [a-z ]{1,30} need be delivered")
WAGER_PRICE_DIFFERENCE = re.compile(r"(?:pay|settle)[^.]{0,100}difference[^.]{0,80}market price")
HIBA_POSSESSION = re.compile(r"(?:donee|recipient)[^.]{0,100}possession only after (?:the )?death|possession[^.]{0,100}(?:donor|giver)[^.]{0,40}death")
GIFT_ALIENATION = re.compile(r"shall not (?:sell|transfer|alienate) or (?:sell|mortgage|transfer)|shall never (?:sell|mortgage)")
GIFT_REVOCATION = re.compile(r"(?:donor|giver)[^.]{0,100}(?:right to cancel|may revoke|right to revoke)[^.]{0,60}gift")

# ---------------------------------------------------------------- rules (each returns (rating, reason) or None)
def r_restraint(t):
    if NONCOMP.search(t) or POST_RESTRAINT.search(t):
        if POST.search(t):
            return "Critical", "Restricts competing activity after the relationship ends; restraints of trade are generally void under section 27 (narrow exceptions, e.g. sale of goodwill)."
        return "Warning", "Restricts competing activity during the term; check scope, duration and area."


def r_exclusivity(t):
    if EXCL.search(t):
        return "Warning", "An exclusive appointment can concentrate supply or customer risk; review its scope, performance conditions, and exit rights."

def r_proceedings(t):
    for pat in (LIMIT_A, LIMIT_B):
        m = pat.search(t)
        if m:
            d = _days(m.group(1), m.group(2))
            if d is None or d < 365:
                return "Critical", "Shortens the time to bring claims (%s); a clause limiting the time to enforce rights is void to that extent under section 28." % m.group(0)[-40:].strip(" ,.")
            return "Warning", "Contractual limit on claim period; compare with the Limitation Act 1908."
    if WAIVE.search(t) or NO_REMEDY.search(t):
        return "Critical", "Waives access to the courts; an absolute restriction on legal proceedings is void under section 28 (arbitration is the main exception)."
    if BARRED.search(t):
        return "Critical", "Bars claims after a short period; see section 28."

def r_penalty(t):
    if (LD.search(t) or FINE.search(t)) and SUM.search(t):
        if REGARDLESS.search(t) or DAILY_FINE.search(t):
            return "Critical", "Fixed sum payable regardless of actual loss; courts award only reasonable compensation up to the named sum under section 74."
        return "Warning", "Fixed fine or sum payable on breach; check that it is reasonable compensation under section 74."
    if FORFEIT.search(t):
        return "Warning", "Forfeiture of money paid; recoverable amount is limited to reasonable compensation under section 74."

def r_unlimited(t):
    if UNLIM.search(t) and not CAP.search(t):
        return "Critical", "Unlimited or fault-independent liability with no cap; compare section 73 (compensation limited to loss naturally arising from the breach)."
    if INDEM.search(t) and BROAD.search(t) and not CAP.search(t):
        if ONESIDE.search(t):
            return "Critical", "Broad indemnity from one party only, with no cap."
        return "Warning", "Broad indemnity with no cap."

def r_termination(t):
    if not TERM.search(t):
        return None
    if ASYM.search(t) or (NOREASON.search(t) and not MUTUAL.search(t)):
        return "Critical", "Termination rights are one-sided or need no notice or reason."
    if ANYTIME.search(t):
        d = _find_days(NOTICE, t)
        if d is None or d < 30:
            return "Warning", "Termination at any time on short or no notice."

def r_renewal(t):
    if RENEW.search(t):
        return "Warning", "Renews automatically; check the opt-out window and renewal length."

def r_unilateral(t):
    if UNILAT.search(t):
        return "Warning", "One party can change terms or decide matters at its own discretion."

def r_foreign(t):
    m = FOREIGN_LAW.search(t) or FOREIGN_SEAT.search(t)
    if m:
        return "Warning", "Foreign governing law or arbitration seat (%s) makes enforcement costly for a Pakistani party." % m.group(1).strip()

def r_arbitrator(t):
    if ARB_ONE.search(t):
        return "Warning", "Arbitrator is chosen by one party, which undermines neutrality."

def r_setoff(t):
    if SETOFF.search(t):
        return "Warning", "Set-off lets one party withhold payment against its own claims."

def r_payment(t):
    m = PAYDAYS.search(t)
    if m and re.search(r"\bpay|invoice|payment", t):
        d = _days(m.group(1), m.group(2))
        if d and d >= 60:
            return "Warning", "Long payment period (%d days)." % d

def r_selfhelp(t):
    if SELFHELP.search(t):
        return "Critical", "Allows taking possession or removing belongings without a court order."


def r_minor_worker(t, context=""):
    if (
        MINOR_AGE.search(context)
        and re.match(r"^(?:work|employment|position)\.", t)
        and re.search(r"\b(?:domestic )?worker\b", t)
    ):
        return "Critical", "The party information identifies a minor as a worker; verify contractual capacity and applicable age-related employment restrictions before relying on this agreement."


def r_minor_partner(t, context=""):
    if (
        (MINOR_AGE.search(t) or MINOR_AGE.search(context))
        and re.search(r"\bthird partner\b", t)
    ):
        return "Critical", "The party information identifies a minor as a full partner; review the minor's permitted status and liability under partnership law."


def r_bonded_labour(t, context=""):
    if BOND_RETENTION.search(t):
        return "Critical", "Employment is tied to repayment of an advance; this may indicate debt-bondage or forced-labour concerns and requires immediate review."


def r_worker_control(t, context=""):
    worker_context = re.search(r"\bdomestic worker\b", context)
    worker_clause = re.search(r"\b(?:domestic )?worker\b", t) or (
        worker_context and re.match(r"^education\.", t)
    )
    if worker_clause and WORKER_CONTROL.search(t):
        return "Critical", "The clause restricts a worker's movement, rest, or education; review applicable labour and child-protection requirements."


def r_wage_delay(t, context=""):
    if WAGE_DELAY.search(t):
        return "Warning", "Delayed or withheld wages require review against applicable wage-payment deadlines and worker coverage."


def r_wage_damage(t, context=""):
    if WAGE_DAMAGE.search(t):
        return "Warning", "Damage-related wage deductions require proof, a fair process, and review under applicable wage-deduction rules."


def r_unpaid_overtime(t, context=""):
    if UNPAID_OVERTIME.search(t):
        return "Warning", "Unpaid additional hours require review against applicable working-hours and overtime rules."


def r_monthly_interest(t, context=""):
    if MONTHLY_INTEREST.search(t):
        return "Warning", "A recurring monthly interest rate in a loan needs jurisdiction- and lender-specific legal review."


def r_property_sale_no_court(t, context=""):
    if PROPERTY_SALE_NO_COURT.search(t):
        return "Critical", "A lender's unilateral sale of a house as security without court process requires review of mortgage formalities and enforcement law."


def r_partner_expulsion(t, context=""):
    if PARTNER_EXPULSION.search(t):
        return "Critical", "A partner's expulsion power without a reason or good-faith safeguard conflicts with the statutory conditions for expulsion."


def r_fraud_waiver(t, context=""):
    if FRAUD_WAIVER.search(t):
        return "Critical", "The clause purports to waive claims even for knowing concealment or fraud; such a waiver may not protect the party responsible."


def r_wager(t, context=""):
    if WAGER_NO_DELIVERY.search(t) and WAGER_PRICE_DIFFERENCE.search(t):
        return "Critical", "The clause provides for price-difference settlement without delivery; review whether it is a genuine supply contract or a wager."


def r_hiba_possession(t, context=""):
    if HIBA_POSSESSION.search(t):
        return "Critical", "The Donee receives possession only after the Donor's death; confirm the declaration, acceptance, and delivery requirements for a completed gift."


def r_gift_alienation(t, context=""):
    if GIFT_ALIENATION.search(t) and re.search(r"\b(?:donee|gift|house|property)\b", t):
        return "Warning", "An absolute restriction on a transferee's ability to sell or mortgage property may be void even if the transfer itself remains effective."


def r_gift_revocation(t, context=""):
    if GIFT_REVOCATION.search(t):
        return "Warning", "An unrestricted right to revoke a completed gift may not be effective; confirm the applicable personal law and facts."


# name, function, section_no (or ""), safer alternative
RULES = [
    ("restraint_of_trade", r_restraint, "27", "Limit any restriction to the period of the relationship, or a short reasonable period, within a defined area and only to protect a legitimate business interest. Rely on confidentiality and non-solicitation terms instead."),
    ("exclusive_appointment", r_exclusivity, "", "Define the exclusive products, territory, minimum performance, and exit rights."),
    ("restricts_legal_proceedings", r_proceedings, "28", "Remove the shortened claim period and any waiver of court access. Allow claims within the period set by the Limitation Act 1908, with arbitration as an agreed option."),
    ("penalty_or_forfeiture", r_penalty, "74", "Provide for a genuine pre-estimate of loss subject to proof, and state that compensation will not exceed the reasonable amount recoverable under the Contract Act 1872. Refund money paid less documented loss."),
    ("unlimited_liability_or_indemnity", r_unlimited, "73", "Cap each party's liability (for example at the fees paid in the previous 12 months), apply the cap to both parties equally, and limit liability to loss caused by that party."),
    ("one_sided_or_short_termination", r_termination, "", "Allow either party to terminate for convenience on at least 30 days' written notice, and for material breach after a cure period of 15 to 30 days."),
    ("auto_renewal", r_renewal, "", "Renew only by written agreement, or allow either party to opt out with 30 to 60 days' notice before renewal."),
    ("unilateral_change", r_unilateral, "", "Allow changes to terms or fees only by written agreement signed by both parties."),
    ("foreign_law_or_seat", r_foreign, "", "Choose the laws of Pakistan and a seat in a Pakistani city unless there is a specific commercial reason to do otherwise."),
    ("arbitrator_chosen_by_one_party", r_arbitrator, "", "Appoint the sole arbitrator by mutual agreement, or through a neutral appointing body if the parties cannot agree."),
    ("set_off", r_setoff, "", "Allow set-off only for undisputed amounts and after written notice."),
    ("long_payment_period", r_payment, "", "Set payment within 30 days of a correct invoice."),
    ("self_help_eviction", r_selfhelp, "", "Remove the right to re-enter or remove belongings without a court order, and require lawful notice and due process."),
]

DOMAIN_RULES = [
    ("minor_worker", r_minor_worker, ACT, "11", "Do not employ a child; obtain advice on age restrictions and contractual capacity before using this agreement."),
    ("minor_full_partner", r_minor_partner, "Partnership Act 1932", "30", "If a minor is involved, document only the status permitted by partnership law and avoid imposing personal liability for firm losses."),
    ("advance_tied_to_work", r_bonded_labour, "Bonded Labour System (Abolition) Act 1992", "4", "Remove any term that prevents a worker from leaving because an advance has not been repaid; handle any lawful repayment separately."),
    ("worker_control_or_education", r_worker_control, "", "", "Provide lawful freedom of movement, rest, and education; obtain specialist review for domestic-work arrangements."),
    ("delayed_or_withheld_wages", r_wage_delay, "Payment of Wages Act 1936", "5", "Pay earned wages within the applicable statutory period, including at termination where the Act applies."),
    ("damage_deduction_from_wages", r_wage_damage, "Payment of Wages Act 1936", "10", "Limit deductions to proven loss and follow the required notice and procedure."),
    ("unpaid_overtime", r_unpaid_overtime, "", "", "Specify lawful working-hour limits and pay overtime where required by the applicable employment law."),
    ("monthly_loan_interest", r_monthly_interest, "", "", "Confirm the lender's status, province, and applicable private-lending restrictions before relying on the rate."),
    ("sale_of_security_without_court", r_property_sale_no_court, "Transfer of Property Act 1882", "67", "Use a properly constituted security and the lawful court process for enforcement."),
    ("partner_expulsion_without_safeguards", r_partner_expulsion, "Partnership Act 1932", "33", "Require a contractually authorized expulsion decision made in good faith with a fair process."),
    ("waiver_of_fraud_claims", r_fraud_waiver, ACT, "17", "Do not exclude liability for knowing concealment or fraud; preserve remedies available to the affected party."),
    ("price_settlement_without_delivery", r_wager, ACT, "30", "Require genuine delivery and payment for the goods, or obtain legal review of any cash-settlement arrangement."),
    ("hiba_possession_deferred", r_hiba_possession, "", "", "Obtain specialist review of declaration, acceptance, possession, and succession implications before relying on the gift."),
    ("absolute_gift_transfer_restriction", r_gift_alienation, "Transfer of Property Act 1882", "10", "Remove an absolute restraint on transfer and obtain review of any narrower condition."),
    ("unrestricted_gift_revocation", r_gift_revocation, "", "", "Obtain specialist review of revocation rights under the applicable personal law before relying on the deed."),
]

REQUIRED = {  # document-level checks
    "governing_law": (re.compile(r"governed by|governing law"), "No governing law clause found."),
    "termination": (re.compile(r"terminat"), "No termination clause found."),
    "dispute_resolution": (re.compile(r"arbitrat|jurisdiction|dispute|courts? (?:at|of|in)"), "No dispute resolution clause found."),
}

def assess_clause(text, heading="", context=""):
    t = re.sub(r"\s+", " ", (heading + ". " + text).lower())
    context_text = re.sub(r"\s+", " ", context.lower())
    fired = []
    for name, fn, sec, alt in RULES:
        res = fn(t)
        if res:
            rating, reason = res
            fired.append({"rule": name, "rating": rating, "reason": reason,
                          "act": ACT, "statute": f"{ACT} s.{sec}" if sec else "",
                          "section_no": sec, "alternative": alt})
    for name, fn, act, sec, alt in DOMAIN_RULES:
        res = fn(t, context_text)
        if res:
            rating, reason = res
            fired.append({"rule": name, "rating": rating, "reason": reason,
                          "act": act, "statute": f"{act} s.{sec}" if sec else "",
                          "section_no": sec, "alternative": alt})
    worst = max((f["rating"] for f in fired), key=lambda r: SEV[r], default="Safe")
    return {"rating": worst, "fired": fired}

def missing_clauses(clauses):
    blob = " ".join(c["text"].lower() for c in clauses if c.get("kind", "clause") == "clause")
    return [{"check": k, "message": msg} for k, (pat, msg) in REQUIRED.items() if not pat.search(blob)]
