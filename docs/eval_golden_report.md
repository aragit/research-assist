# Medario Golden Evaluation Report

- Generated: 2026-12-30 20:04:04
- DB under test: temp copy `/tmp/kb_golden.sqlite` (production untouched)
- LLM disabled (`allow_llm=False`); deterministic routing.

## Summary

| Metric | Value |
|---|---|
| Single-case route accuracy | 31/31 |
| FAQ Hit@1 | 13/13 |
| FAQ MRR@3 | 1.000 |
| Faithfulness violations | 0 |
| Escalation/calibration failures | 0 |
| OOD escalation correct | 3/3 |
| Dialogues passed | 3/3 |
| Compound passed | 2/2 |
| Pending dedup (delta) | 1 (OK) |
| Latency p50/p95/max (ms) | 25/306/324 |
| **OVERALL** | **PASS** |

## Single queries

| qid | query | chip | exp | act | conf | ms | fb | result | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Novorapid | بیمه تامین اجتماعی | kb | kb | 1.00 | 14 | no | **PASS** | item/تامین novorapid |
| 2 | novorapid | بیمه سلامت | kb | kb | 1.00 | 8 | no | **PASS** | item/سلامت novorapid |
| 3 | sodium chloride | هردو بیمه | kb | kb | 1.00 | 5 | no | **PASS** | item/هردو sodium chloride |
| 4 | ringer | هردو بیمه | kb | kb | 1.00 | 5 | no | **PASS** | item/هردو ringer |
| 5 | dextrose | هردو بیمه | kb | kb | 1.00 | 6 | no | **PASS** | item/هردو dextrose |
| 6 | uric | بیمه تامین اجتماعی | kb | kb | 1.00 | 11 | no | **PASS** | item/تامین uric |
| 7 | pap liq | بیمه سلامت | kb | kb | 1.00 | 8 | no | **PASS** | item/سلامت pap |
| 8 | 01141 | همه | kb | kb | 1.00 | 12 | no | **PASS** | code/all |
| 9 | ointment | همه | kb | kb | 1.00 | 13 | no | **PASS** | ointment/all (rahnama) |
| 10 | ام ار ای پروستات | همه | kb | kb | 1.00 | 10 | no | **PASS** | misaligned/all |
| 11 | mri lumbar | بیمه سلامت | kb | kb | 1.00 | 8 | no | **PASS** | mri/سلامت |
| 12 | prostat | همه | kb | kb | 0.77 | 13 | no | **PASS** | prostate/all |
| 13 | انسولین نوورپید | بیمه تامین اجتماعی | kb | kb | 1.00 | 25 | no | **PASS** | alias/پس->لاتin novorapid |
| 14 | سدیم کلراید | هردو بیمه | kb | kb | 1.00 | 17 | no | **PASS** | alias/سدیم->sodium chloride |
| 15 | دکستروز | هردو بیمه | kb | kb | 1.00 | 17 | no | **PASS** | alias/دکستروز->dextrose |
| 16 | رمز عبور بیمه سلامت را فراموش کردم | همه | faq | faq | 0.95 | 91 | yes | **PASS** | faq/pw/سلامت |
| 17 | مز عبور بیمه سلامت را فراموش کردم | همه | faq | faq | 0.94 | 28 | yes | **PASS** | faq/pw typo |
| 18 | رمز عبور تامین رو میخواستم | همه | faq | faq | 0.95 | 51 | yes | **PASS** | faq/pw/تامین |
| 19 | شناسه سیام | همه | faq | faq | 0.87 | 57 | yes | **PASS** | faq/siam |
| 20 | مداریو پیام میده به هیچ بیمه ای متصل نیس | همه | faq | faq | 0.95 | 53 | yes | **PASS** | faq/connection |
| 21 | شماره تلفن میدید | همه | faq | faq | 0.93 | 26 | yes | **PASS** | faq/contact |
| 22 | کد نیروهای مسلح | نیروهای مسلح | faq | faq | 0.67 | 33 | yes | **PASS** | faq/armed-code |
| 23 | برا نیروهای مسلح میشه راهنمایی بفرمایید | نیروهای مسلح | faq | faq | 0.95 | 34 | yes | **PASS** | faq/armed-info |
| 24 | چگونگی احراز هویت در بیمه ی نیروهای مسلح | نیروهای مسلح | faq | faq | 0.95 | 22 | yes | **PASS** | faq/armed-auth |
| 25 | چجوری تو مداریو شروع به ثبت نسخه کنم؟ | همه | faq | faq | 0.95 | 29 | yes | **PASS** | faq/register |
| 26 | چگونه توی نسخه تحت وب نسخه پرمصرف ایجاد  | همه | faq | faq | 0.95 | 28 | yes | **PASS** | faq/expensive-rx |
| 27 | اپلیکیشن کی درست میشه | همه | faq | faq | 0.95 | 29 | yes | **PASS** | faq/app |
| 28 | تغییر شماره در مداریو | همه | faq | faq | 0.89 | 26 | yes | **PASS** | faq/change-phone |
| 31 | آب و هوای تهران چطوره؟ | همه | escalate | escalation | 0.00 | 324 | no | **PASS** | ood/weather |
| 32 | xyz999notadrug | بیمه تامین اجتماعی | escalate | escalation | 0.00 | 314 | no | **PASS** | ood/nonsense |
| 33 | چطور پارکینگ طبقه بندی کار میکنه؟ | همه | escalate | escalation | 0.00 | 306 | no | **PASS** | ood/unrelated |

## Dialogues

| qid | name | routes | ins | intent | result |
|---|---|---|---|---|---|
| 34 | novorapid->سلامت follow-up | kb > kb | - | - | **PASS** |
| 35 | password follow-up inherits | faq > faq | - | - | **PASS** |
| 36 | armed forces sequence | faq > faq | - | - | **PASS** |

## Compound

| qid | query | route | has_item | has_operational | result |
|---|---|---|---|---|---|
| 29 | ثبت نوورپید و رمز عبورم رو هم فراموش کرد | kb | True | True | **PASS** |
| 30 | کد نیروهای مسلح و رمز عبورم رو فراموش کر | faq | True | True | **PASS** |

## Notes

- Persian->Latin aliases (انسولین نوورپید→novorapid, سدیم کلراید→sodium chloride, etc.) improve KB hit rate.
- 'همه' = wildcard (no insurance filter); 'هردو بیمه' = dual-coverage literal filter.
- OOD must escalate AND return confidence < 0.7 (calibration).
- Repeated OOD query must add exactly 1 pending row (dedup on normalized text).
- The hash-embedding fallback is used for FAQ (method=bm25+hash) when sentence-transformers is unavailable; full-text intent queries score well, very short/ambiguous queries may escalate (documented limitation).
