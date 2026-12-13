"""Shared JudgeSim V5.2 action vocabulary and request-level scorer."""
from collections import Counter
GROUPS = {
  "acquit": ["acquit"],
  "grant_bail": ["grant_bail"],
  "refuse_bail": ["refuse_bail"],
  "cancel_bail": ["cancel_bail"],
  "require_security": ["require_security"],
  "discharge_sureties": ["discharge_sureties"],
  "release": ["release"],
  "return_to_custody": ["return_to_custody"],
  "custody_credit": ["custody_credit"],
  "decline_death_confirmation": ["decline_death_confirmation"],
  "refuse_enhancement": ["refuse_capital_restoration", "refuse_enhancement"],
  "refuse_leave": ["refuse_leave"],
  "convert_to_appeal": ["convert_to_appeal"],
  "remand": ["remand"],
  "reconsider": ["reconsider"],
  "set_aside": ["expunge", "invalidate", "recall_order", "revoke_suspension", "set_aside"],
  "preserve": ["preserve", "preserve_acquittal", "preserve_attachment", "preserve_bail", "preserve_confiscation", "preserve_jurisdiction", "uphold_marriage"],
  "restore": ["restore"],
  "modification": ["correct_mutation", "limit_recovery", "modification"],
  "interim_protection": ["interim_protection", "stay_suit"],
  "continue_proceedings": ["continue_inquiry", "continue_investigation", "continue_proceedings", "continue_promotion_process"],
  "procedural_permission": ["cross_examination", "permit_defence", "permit_evidence", "recall_witness", "waive_appearance"],
  "dismiss": ["dismiss", "dismiss_reference", "dismiss_suit", "dismiss_with_applications", "reject_on_merits"],
  "threshold_dismissal": ["decline_jurisdiction", "dismiss_in_limine", "dismiss_no_standing", "dismiss_nonmaintainable", "dismiss_premature", "dismiss_time_barred", "limitation", "refuse_for_delay", "reject_plaint"],
  "close_as_infructuous": ["close_as_infructuous"],
  "deny_relief": ["decline_declaration", "decline_intervention", "deny_back_benefits", "deny_charges", "deny_correction", "deny_dower", "deny_jactitation", "deny_markup", "deny_property_share", "deny_relief", "refuse_discharge", "refuse_enforcement", "refuse_mandamus", "refuse_parallel_enforcement", "refuse_regularization", "refuse_reimbursement", "refuse_restoration", "refuse_second_fir", "refuse_stay", "refuse_suspension", "refuse_transfer", "refuse_upgrade", "reject_allotment", "reject_objection", "reject_service_claim", "reject_vires_challenge"],
  "award_costs": ["award_costs"],
  "financial_relief": ["award_dower", "award_interest", "award_maintenance", "enhance_compensation", "extend_benefits", "fix_compensation", "pay_conditional_arrears"],
  "property_relief": ["allot_or_compensate", "award_dowry_or_value", "conditional_forfeiture", "conditional_possession", "deliver_possession", "exchange_plot", "return_property", "unfreeze_accounts"],
  "direction": ["apply_notification", "approve_scheme", "direction", "dispose_with_observations", "enforce_order", "enforce_terms", "exclude_regulatory_duty", "expedite_trial", "extend_time", "issue_certificate", "issue_passport", "prescribe_requirements", "register_charge", "regulate_visits", "remove_contribution", "remove_restriction", "report_compliance", "restrict_allotments", "transmit_order", "verify_entitlement"],
  "conditional_payment": ["conditional_payment"],
  "suspend_sentence": ["suspend_sentence"],
  "transfer_custody": ["transfer_custody"]
}
ALIASES = {old:new for new, group in GROUPS.items() for old in group}
if len(ALIASES)!=123 or sum(map(len,GROUPS.values()))!=123:
    raise ValueError('Missing or repeated V5.1 aliases')
# Validation can include a conviction even though V5.1 has no such tag.
RESERVED = ('convict',)
VOCAB = tuple(sorted(GROUPS))
ACCEPTED = set(VOCAB).union(RESERVED)
if any(ALIASES.get(k,k)!=k for k in VOCAB):
    raise ValueError('Non-idempotent action mapping')

def canonical(tags):
    if not isinstance(tags,list) or not tags or not all(isinstance(t,str) for t in tags):
        raise ValueError('Expected a nonempty list of action strings')
    result = {ALIASES.get(tag,tag) for tag in tags}
    unknown = result.difference(ACCEPTED)
    if unknown:
        raise ValueError(f'Unknown action tags {unknown}')
    return sorted(result)

def score_decisions(reference, prediction):
    """For complete labeled decision sets only. Never infer extent from verdict."""
    def index(rows):
        result={}
        for row in rows:
            key=row['id']
            if key in result:
                raise ValueError('Duplicate request ID')
            result[key]=row
        return result
    gold=index(reference)
    pred=index(prediction)
    if not gold or gold.keys()!=pred.keys():
        raise ValueError('Request IDs differ or no decisions')
    scores=Counter(requests=len(gold))
    for key,g in gold.items():
        p=pred[key]
        if any(g[field]!=p[field] for field in ('requester','affected')):
            raise ValueError(f'Party mismatch on request {key}')
        target=set(canonical(g['operative_actions']))
        actual=set(canonical(p['operative_actions']))
        scores['formal_correct']+=g['formal_verdict']==p['formal_verdict']
        if g['relief_extent']!='undetermined':
            scores['extent_scored']+=1
            scores['extent_correct']+=g['relief_extent']==p['relief_extent']
        scores['exact_actions']+=target==actual
        scores['tp']+=len(actual & target)
        scores['fp']+=len(actual-target)
        scores['fn']+=len(target-actual)
    return scores

def metrics(counts):
    t,p,n=(counts[k] for k in ('tp','fp','fn'))
    def ratio(a,b):
        return a/b if b else None
    return dict(counts,precision=ratio(t,t+p),recall=ratio(t,t+n),
                micro_f1=ratio(2*t,2*t+p+n),
                exact_rate=ratio(counts['exact_actions'],counts['requests']))

if __name__=='__main__':
    import json,sys
    def load(path):
        with open(path,encoding='utf-8-sig') as stream:
            rows=list(map(json.loads,stream))
        result={r['judgment_id']:r['decisions'] for r in rows}
        if len(result)!=len(rows) or not rows:
            raise ValueError('Missing or duplicate judgments')
        return result
    ref,hyp=map(load,sys.argv[1:])
    if ref.keys()!=hyp.keys():
        raise ValueError('Judgment sets differ')
    tally=Counter()
    for jid in ref:
        tally.update(score_decisions(ref[jid],hyp[jid]))
    print(json.dumps(metrics(tally),indent=2))
