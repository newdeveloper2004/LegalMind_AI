# LegalMind evaluation report

Adapter: `adapter_phase2` · base model: `unsloth/llama-3-8b-Instruct-bnb-4bit` · greedy decoding

## Fine-tuned model on the test splits

| Test | Items | Main scores |
|---|---|---|
| Clause type (ledgar_type) | 1933 | accuracy 77.7%, macro-F1 76.1%, weighted-F1 76.9% |
| Clause type (cuad_type) | 804 | accuracy 76.5%, macro-F1 71.2%, weighted-F1 74.8% |
| Clause type (all) | 2737 | accuracy 77.3%, macro-F1 74.7%, weighted-F1 76.3% |
| Clause finding | 120 | present/absent accuracy 95.8%, quote token-F1 80.6% |
| Judge simulation | 120 | verdict accuracy 41.7%, macro-F1 35.5%, all 5 sections 100.0%, ungrounded citations 0.0% |
| Legal Q&A | 140 | token-F1 65.4%, ROUGE-L 57.4%, abstain recall 95.0% / precision 100.0%, ungrounded citations 0.0% |

## Fine-tuned vs base Llama 3 8B (same items)

| Metric | Base | Fine-tuned |
|---|---|---|
| Clause type accuracy | 4.0% | 76.7% |
| Clause type macro-F1 | 2.6% | 73.6% |
| Clause present/absent accuracy | 73.3% | 93.3% |
| Verdict accuracy | 0.0% | 35.0% |
| Rulings with all 5 sections | 37.5% | 100.0% |
| Q&A token-F1 | 42.7% | 64.5% |
| Q&A ROUGE-L | 32.2% | 57.0% |
| Abstain recall | 60.0% | 80.0% |

## Judge simulation: per verdict

| Verdict | Cases | Precision | Recall | F1 |
|---|---|---|---|---|
| Petition Dismissed | 37 | 47.6% | 54.1% | 50.6% |
| Appeal Dismissed | 16 | 44.4% | 50.0% | 47.1% |
| Disposed With Directions | 15 | 44.4% | 26.7% | 33.3% |
| Petition Accepted | 14 | 26.9% | 50.0% | 35.0% |
| Acquitted | 12 | 53.8% | 58.3% | 56.0% |
| Appeal Allowed | 11 | 30.0% | 27.3% | 28.6% |
| Case Remanded | 10 | 0.0% | 0.0% | 0.0% |
| Order Modified | 5 | 100.0% | 20.0% | 33.3% |

Most common confusions: Petition Dismissed -> Petition Accepted (8); Petition Accepted -> Petition Dismissed (6); Disposed With Directions -> Petition Accepted (5); Disposed With Directions -> Petition Dismissed (5); Case Remanded -> Petition Accepted (4); Appeal Dismissed -> Acquitted (4); Case Remanded -> Petition Dismissed (4)

## Q&A by question type

| Type | Items | Token-F1 | ROUGE-L |
|---|---|---|---|
| abstain | 20 | 95.7% | 95.4% |
| citizen_advice | 20 | 55.7% | 50.3% |
| contract_analysis | 20 | 54.3% | 39.6% |
| judicial_reasoning | 20 | 53.5% | 40.4% |
| law_lookup | 20 | 92.7% | 92.7% |
| legal_issue | 20 | 86.2% | 85.1% |
| statute_explain | 20 | 50.3% | 36.5% |

## Clause types: weakest 10 and strongest 10 (F1, labels with 5+ test items)

Weakest: notice period to terminate renewal 0.0% (n=15); jurisdictions 9.5% (n=20); general 17.4% (n=20); applicable laws 31.6% (n=20); indemnity 32.0% (n=20); uncapped liability 34.3% (n=27); affiliate license-licensee 35.3% (n=12); affiliate license-licensor 36.4% (n=8); license grant 38.2% (n=47); submission to jurisdiction 41.0% (n=20)

Strongest: waiver of jury trials 97.6% (n=20); insurance 98.4% (n=32); base salary 100.0% (n=20); benefits 100.0% (n=20); brokers 100.0% (n=20); erisa 100.0% (n=20); governing law 100.0% (n=52); solvency 100.0% (n=20); transactions with affiliates 100.0% (n=20); vacations 100.0% (n=20)
