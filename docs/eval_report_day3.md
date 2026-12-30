# Medario RAG Evaluation — Day 3 (headless, 10 queries)

- Generated: 2026-12-31 06:37:29
- DB under test: temp copy `/tmp/kb_eval.sqlite` (production `data/processed/kb.sqlite` untouched)
- LLM disabled (`allow_llm=False`) for determinism; routing is retrieval-only.

## Summary metrics

| Metric | Value |
|---|---|
| Route accuracy | 100.0% (11/11) |
| FAQ Hit@1 | 100.0% |
| FAQ MRR@3 | 1.000 |
| Faithfulness violations | 0 |
| Escalation/calibration failures | 0 |
| Latency p50 / p95 / max (ms) | 114.4 / 492.8 / 492.8 |
| pending_questions before → after (delta) | 0 → 2 (+2) |
| #9 pending delta (want 1) | 1 |
| #10 pending delta after 2 runs (want 1, dedup) | 1 |
| #10 `xyz999notadrug` unique pending rows (want 1) | 1 |

## Per-query results

| # | Query | Chip | Expected | Actual | Conf | Latency(ms) | Fallback | Result | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Novorapid | بیمه تامین اجتماعی | kb | kb | 1.000 | 99.4 | no | **PASS** |  |
| 2 | 01141 | همه | kb | kb | 1.000 | 73.2 | no | **PASS** |  |
| 3 | ointment | همه | kb | kb | 1.000 | 57.2 | no | **PASS** |  |
| 4 | u/a | بیمه تامین اجتماعی | kb | kb | 1.000 | 35.5 | no | **PASS** |  |
| 5 | ام ار ای پروستات | همه | kb | kb | 1.000 | 65.1 | no | **PASS** |  |
| 6 | رمز عبور بیمه سلامت را فراموش کردم | همه | faq | faq | 0.950 | 303.8 | yes | **PASS** |  |
| 7 | مز عبور بیمه سلامت را فراموش کردم | همه | faq | faq | 0.944 | 114.4 | yes | **PASS** |  |
| 8 | کد نیروهای مسلح | نیروهای مسلح | faq_or_kb | faq | 0.666 | 127.0 | yes | **PASS** |  |
| 9 | آب و هوای تهران چطوره؟ | همه | escalate | escalation | 0.000 | 492.8 | no | **PASS** |  |
| 10 | xyz999notadrug | بیمه تامین اجتماعی | escalate | escalation | 0.000 | 482.7 | no | **PASS** | pending delta for q=1 (want 1, dedup) |

## Notes on metrics

- **Route accuracy**: `escalate` ≡ `escalation`; `faq_or_kb` accepts either `faq` or `kb`.
- **Hit@1 / MRR@3**: evaluated on FAQ cases expecting `intent_id==13` (#6/#7) by re-retrieving via `FAQHybridRetriever` (top-3).
- **Faithfulness/Groundedness**: every 5–6 digit code token in a KB answer must appear in the cited source row's `codes`; escalation with empty answer is considered faithful.
- **Calibration**: out-of-scope #9/#10 must escalate AND return confidence < 0.7 (guards the hash-fallback false-positive).
- **HITL dedup**: #10 is run twice (normal + extra spaces); `pending_questions` must gain exactly one new row for that query (dedup on normalized text).
- **Fallback visibility**: `degraded_fallback` and `method=bm25+hash` are surfaced when the lightweight embedding fallback is used.

## Detailed per-case evidence

### #1 — PASS

- Query: `Novorapid`  
- Chip: `بیمه تامین اجتماعی`  
- Expected/Actual: `kb` / `kb`  
- Confidence: 1.000  
- Latency: 99.4 ms  
- Fallback: no  
- Answer: `لطفا در قسمت دارو تایپ شود novorapid [guide] با کنتراست یعنی با تزریق ماده حاجب...`  

### #2 — PASS

- Query: `01141`  
- Chip: `همه`  
- Expected/Actual: `kb` / `kb`  
- Confidence: 1.000  
- Latency: 73.2 ms  
- Fallback: no  
- Answer: `لطفا در قسمت دارو تایپ کنید sodium chloride 0.9 % 1000 [codes] 01141 t...`  

### #3 — PASS

- Query: `ointment`  
- Chip: `همه`  
- Expected/Actual: `kb` / `kb`  
- Confidence: 1.000  
- Latency: 57.2 ms  
- Fallback: no  
- Answer: `لطفا در قسمت دارو تایپ کنید sodium chloride (این سرم حاوی قند نبوده فقط دارای آب و نمک هست) [guide] ointment یعنی پماد...`  

### #4 — PASS

- Query: `u/a`  
- Chip: `بیمه تامین اجتماعی`  
- Expected/Actual: `kb` / `kb`  
- Confidence: 1.000  
- Latency: 35.5 ms  
- Fallback: no  
- Answer: `لطفا در قسمت آزمایش تایپ کنید u/a [codes] 800200 s [guide] PARENTERAL یعنی تزریقی...`  

### #5 — PASS

- Query: `ام ار ای پروستات`  
- Chip: `همه`  
- Expected/Actual: `kb` / `kb`  
- Confidence: 1.000  
- Latency: 65.1 ms  
- Fallback: no  
- Answer: `ام ار ای پروستات...`  

### #6 — PASS

- Query: `رمز عبور بیمه سلامت را فراموش کردم`  
- Chip: `همه`  
- Expected/Actual: `faq` / `faq`  
- Confidence: 0.950  
- Latency: 303.8 ms  
- Fallback: yes  
- Answer: `پیشنهاد میکنم تا جهت بازیابی رمز عبور بیمه سلامتتون از طریق لینک زیر وارد سامانه بیمه سلامت شوید https://eservices.ihio.gov.ir/sso/?ajt=66cece3690d115609a84b12e5daef54d و با ورود از طریق کدملی و شماره تماستون به اکانتتون در این سامانه، جهت بازیابی رمز عبور طی مراحل زیر اقدام کنید. نام کاربریتون هم ط...`  

### #7 — PASS

- Query: `مز عبور بیمه سلامت را فراموش کردم`  
- Chip: `همه`  
- Expected/Actual: `faq` / `faq`  
- Confidence: 0.944  
- Latency: 114.4 ms  
- Fallback: yes  
- Answer: `پیشنهاد میکنم تا جهت بازیابی رمز عبور بیمه سلامتتون از طریق لینک زیر وارد سامانه بیمه سلامت شوید https://eservices.ihio.gov.ir/sso/?ajt=66cece3690d115609a84b12e5daef54d و با ورود از طریق کدملی و شماره تماستون به اکانتتون در این سامانه، جهت بازیابی رمز عبور طی مراحل زیر اقدام کنید. نام کاربریتون هم ط...`  

### #8 — PASS

- Query: `کد نیروهای مسلح`  
- Chip: `نیروهای مسلح`  
- Expected/Actual: `faq_or_kb` / `faq`  
- Confidence: 0.666  
- Latency: 127.0 ms  
- Fallback: yes  
- Answer: `درمانگر محترم چنانچه کد مرکز محل مورد نظر خدمت خود را در دسترس ندارید طبق متن زیر نسبت به دسترسی به کد مراکزتان اقدام بفرمایید:  1)از طریق لینک  https://esakhad.esata.ir:9092/authentication/login   وارد شوید .   سپس از طریق ورود با رمز پویا با درج  کردن نام کاربری( کد ملی) و شماره همراه به پنل کاربر...`  

### #9 — PASS

- Query: `آب و هوای تهران چطوره؟`  
- Chip: `همه`  
- Expected/Actual: `escalate` / `escalation`  
- Confidence: 0.000  
- Latency: 492.8 ms  
- Fallback: no  
- Escalation reason: `no kb/faq hits`  

### #10 — PASS

- Query: `xyz999notadrug`  
- Chip: `بیمه تامین اجتماعی`  
- Expected/Actual: `escalate` / `escalation`  
- Confidence: 0.000  
- Latency: 482.7 ms  
- Fallback: no  
- Escalation reason: `no kb/faq hits`  
- Runs: 2 (dedup checked)
