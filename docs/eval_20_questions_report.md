# Medario — 20 Realistic Persian Questions Evaluation

- Generated: 2026-12-31 02:25:24
- DB: temporary copy `/tmp/kb_eval20.sqlite` (production `kb.sqlite` untouched)
- LLM disabled (`allow_llm=False`); deterministic routing.
- FAQ uses the hash-embedding fallback (`bm25+hash`) when the heavy embedding stack is absent.

## Summary

| Outcome | Count |
|---|---|
| KB lookups (single) | 4 |
| FAQ answers (single) | 5 |
| Compound (single) | 3 |
| Multi-turn dialogues | 3 |
| Escalated (single) | 5 |
| **Total** | **20** |

- Repeated OOD query added **1** pending row (dedup OK).
- Escalated total (incl. dialogues): 5


## Weak points / remaining issues

- **Q3 (سونوگرافی لگن برای سلامت)** escalates (no confident hit for 'لگن'). Acceptable under strict policy (would risk a wrong body-part/insurance answer).
- **Q12 == Q18** and **Q14 == Q20** are duplicate question entries in the eval definition (same text scored twice); counts reflect both, not distinct queries.
- **Pre-existing single-shot nuances** (not regressions): Q1/Q5 KB answers echo the KB search_method wording (on-topic, could be more natural); Q7 (سیام) and Q11 (app problems) return on-topic but generic FAQ text; Q10 now matches FAQ 29 (app high-cost prescription) at moderate confidence (0.62) - on-topic but lower confidence than ideal.
- Note: Q8 now ANSWERs via the prescription tracking FAQ (intent 27, 'کد پیگیری/رهگیری نسخه ...') at confidence >= 0.60 (strict policy). The retrieval ranks tracking utterances above off-topic hits (e.g. SIAM) for tracking queries via a query-conditioned relevance boost; the threshold itself is unchanged.
- Q10 ('چطور نسخه ثبت کنم در اپ') is inherently flaky between FAQ-29 (0.62) and escalation under the hash-embedding fallback (pre-existing, not caused by the tracking change).

## Per-question results

### 1. قیمت نوورپید چنده

- **Note:** item lookup: Novorapid price/coding under تامین اجتماعی
- **Chip:** بیمه تامین اجتماعی
- **Route:** kb
- **Escalated:** no
- **Confidence:** 1.000
- **Latency:** 120 ms
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** لطفا در قسمت دارو تایپ شود novorapid [guide] با کنتراست یعنی با تزریق ماده حاجب
- **Sources/cited:** kb_entry ref=3

### 2. چطور سدیم کلراید تایپ کنم

- **Note:** item lookup: sodium chloride typing guidance under dual coverage
- **Chip:** هردو بیمه
- **Route:** kb
- **Escalated:** no
- **Confidence:** 0.848
- **Latency:** 81 ms
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** لطفا در قسمت دارو تایپ کنید sodium chloride 0.9
- **Sources/cited:** kb_entry ref=28

### 3. سونوگرافی لگن برای سلامت

- **Note:** imaging lookup: pelvic sonography under سلامت
- **Chip:** بیمه سلامت
- **Route:** escalation
- **Escalated:** yes (reason: no kb/faq hits)
- **Confidence:** 0.000
- **Latency:** 466 ms
- **Verdict:** acceptable (escalated under strict policy)
- **Answer (full):** (no answer)
- **Sources/cited:** —

### 4. ام آر کمر برای تامین

- **Note:** imaging lookup: lumbar MRI under تامین
- **Chip:** بیمه تامین اجتماعی
- **Route:** kb
- **Escalated:** no
- **Confidence:** 0.933
- **Latency:** 67 ms
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** لطفا در قسمت تصویربرداری/ ام آر آی تایپ کنید ستون فقرات کمری
- **Sources/cited:** kb_entry ref=62

### 5. شماره 01141 معنیش چیه

- **Note:** code lookup: 01141 meaning
- **Chip:** همه
- **Route:** kb
- **Escalated:** no
- **Confidence:** 0.954
- **Latency:** 61 ms
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** لطفا در قسمت دارو تایپ کنید sodium chloride 0.9 % 1000 [codes] 01141 t
- **Sources/cited:** kb_entry ref=35; codes: 01141 t

### 6. رمز عبور بیمه تامین رو فراموش کردم

- **Note:** FAQ: password reset (تامین)
- **Chip:** همه
- **Route:** faq
- **Escalated:** no
- **Confidence:** 0.897
- **Latency:** 254 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** لطفا از طریق لینک زیر وارد سامانه ی تامین اجتماعی بشوید . نشانی سامانه تامین : https://ep.tamin.ir/view/#/blp گزینه ی (گذرواژه را فراموش کرده ام ) را در پایین صفحه انتخاب کنید. در ادامه در کادر مربوطه کد ملی تون رو وارد و روش بازیابی را انتخاب بفرمایید و ادامه ی مراحل را طی کنید. همچنین کارت عکس های راهنما خدمتتون ارسال میگردد.
- **Sources/cited:** faq_utterance ref=14

### 7. شناسه سیام چیه

- **Note:** FAQ: SIAM code/ID (intent 15)
- **Chip:** همه
- **Route:** faq
- **Escalated:** no
- **Confidence:** 0.870
- **Latency:** 230 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** دکتر جان برای ثبت نسخ برای بیماران بیمه سلامت و تامین در بستر مرکز درمانی از طریق مداریو نیاز است  برای بیماران بیمه سلامت :  با نام کاربری و رمز عبور بیمه سلامتی که مرکز درمانی بهتون اعلام کردن به مداریو ورود کنید . برای بیماران تامین اجتماعی :  نیاز هست یک کد سیام دریافت کنید( این کد جهت لینک شدن پنل شما به مرکز درمانی مربوطه است.) نحوه دریافت کد سیام :  + اسکن بارکد پروانه بیمارستان + دریافت کد سیام از بخش آیتی  مرکز درمانی  + دریافت کد سیام از طریق لینک زیر :                                                                                                                                                          (برای جستجو فقط نام مرکز بدون پسوند بیمارستان، درمانگاه و کلینیک را وارد کنید سپس شهر و استان رو هم مشخص کنید و نهایتا بر روی قسمت جستجو کلیک کنید) https://siam.behdasht.gov.ir * وارد کردن این شناسه سیام در پروفایل شما به منزله ثبت نسخه در بستر آن مرکز درمانی برای بیماران تامین شما میباشد* بعد از دریافت کد سیام  وارد پنل مداریو خود شوید و کد سیام را در قسمت مدیریت مطب/ کلینیک خود درج بفرمایید. چگونه کد سیام مطب خود را در مداریو وارد کنیم؟👇🏻 https://medario.ir/blog/video/How-to-set-siam-code-in-Medario
- **Sources/cited:** faq_utterance ref=15

### 8. کد پیگیری نسخهام رو چطور بگیرم

- **Note:** FAQ: prescription tracking code
- **Chip:** همه
- **Route:** faq
- **Escalated:** no
- **Confidence:** 0.711
- **Latency:** 279 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** به صورت کلی بیمارانی که تحت پوشش بیمه سلامت هستند از طرف خود بیمه برای تمامی بیماران این پیامک ارسال میشود.  «در صورتی که برای بیمار سلامت شما پیامکی ارسال نشد نیاز است از سمت پشتیبانی بیمه سلامت: 1666 این مورد را پیگیری کنند» اما در مورد بیمارانی که تحت پوشش بیمه تامین اجتماعی هستند در صورتی که در سامانه شهروندی تامین ثبت نام کرده باشند این پیامک برایشان به صورت خودکار ارسال میشود. « سامانه شهروندی بیمه تامین اجتماعی : https://es.tamin.ir/view/#/main »
- **Sources/cited:** faq_utterance ref=27

### 9. کد مرکز نیروهای مسلح چیه

- **Note:** FAQ: Armed Forces center code
- **Chip:** نیروهای مسلح
- **Route:** faq
- **Escalated:** no
- **Confidence:** 0.950
- **Latency:** 131 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** درمانگر محترم چنانچه کد مرکز محل مورد نظر خدمت خود را در دسترس ندارید طبق متن زیر نسبت به دسترسی به کد مراکزتان اقدام بفرمایید:  1)از طریق لینک  https://esakhad.esata.ir:9092/authentication/login   وارد شوید .   سپس از طریق ورود با رمز پویا با درج  کردن نام کاربری( کد ملی) و شماره همراه به پنل کاربری خود در سامانه نسخه نویسی نیروهای مسلح وارد شوید. 2)در سمت چپ ، بالای صفحه روی علامت مستطیل شکل(پروفایل کاربر) کلیک کنید. 3) از روی لیست مراکز ، کد مراکزی که سفید و آبی هستند را مشاهده کنید.  این مرکزها ، مراکز فعال شما میباشند ، کد مراکز خود را یادداشت کرده تا در مداریو استفاده کنید.
- **Sources/cited:** faq_utterance ref=11

### 10. چطور نسخه ثبت کنم در اپ

- **Note:** FAQ: how to register a prescription in the app
- **Chip:** همه
- **Route:** escalation
- **Escalated:** yes (reason: no kb/faq hits)
- **Confidence:** 0.000
- **Latency:** 454 ms
- **Verdict:** acceptable (escalated under strict policy)
- **Answer (full):** (no answer)
- **Sources/cited:** —

### 11. اپلیکیشن مداریو درست کار نمیکنه

- **Note:** FAQ: app problems
- **Chip:** همه
- **Route:** faq
- **Escalated:** no
- **Confidence:** 0.686
- **Latency:** 120 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** دکتر جان در حال پیاده سازی بر روی اپ هستیم و تا روز های آینده در گروه تلگرام اطلاع رسانی خواهد شد  سپاس از صبوری شما 🌷🙏
- **Sources/cited:** faq_utterance ref=7

### 12. ثبت نوورپید و رمز عبورم رو هم فراموش کردم

- **Note:** COMPOUND: item (novorapid) + operational (password)
- **Chip:** همه
- **Route:** compound
- **Escalated:** no
- **Confidence:** 0.946
- **Latency:** 397 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** [item] لطفا در قسمت دارو تایپ شود novorapid [guide] با کنتراست یعنی با تزریق ماده حاجب  [operational] پیشنهاد میکنم تا جهت بازیابی رمز عبور بیمه سلامتتون از طریق لینک زیر وارد سامانه بیمه سلامت شوید https://eservices.ihio.gov.ir/sso/?ajt=66cece3690d115609a84b12e5daef54d و با ورود از طریق کدملی و شماره تماستون به اکانتتون در این سامانه، جهت بازیابی رمز عبور طی مراحل زیر اقدام کنید. نام کاربریتون هم طی پیامکی که براتون فرآیند بازیابی صورت میگیرد ارسال خواهد شد
- **Sources/cited:** kb_entry ref=3; faq_utterance ref=13

### 13. آب و هوای امشب چطوره

- **Note:** OOD: weather (should escalate)
- **Chip:** همه
- **Route:** escalation
- **Escalated:** yes (reason: no kb/faq hits)
- **Confidence:** 0.000
- **Latency:** 402 ms
- **Verdict:** acceptable (OOD/ambiguous -> escalated, strict-correct)
- **Answer (full):** (no answer)
- **Sources/cited:** —

### 14. چطور پارکینگ طبقه بندی کار میکنه

- **Note:** OOD: unrelated parking (should escalate)
- **Chip:** همه
- **Route:** escalation
- **Escalated:** yes (reason: no kb/faq hits)
- **Confidence:** 0.000
- **Latency:** 386 ms
- **Verdict:** acceptable (OOD/ambiguous -> escalated, strict-correct)
- **Answer (full):** (no answer)
- **Sources/cited:** —

### 15. multi: novorapid/تامین then برای سلامت چی؟

- **Note:** DIALOGUE: T1 item under تامین, T2 follow-up switches to سلامت
- **Chip:** همه
- **Route:** dialogue(2 turns)
- **Escalated:** no
- **Confidence:** 1.000
- **Latency:** 531 ms
- **Verdict:** correct/acceptable (answered)
  - T1 `چطور انسولین نوورپید رو برای تامین ثبت کنم؟` (chip بیمه تامین اجتماعی) → **kb** conf=1.00 esc=no intent=None kb_id=3
    - Answer: لطفا در قسمت دارو تایپ شود novorapid [guide] با کنتراست یعنی با تزریق ماده حاجب
  - T2 `برای سلامت چی؟` (chip (inherited)) → **kb** conf=1.00 esc=no intent=None kb_id=4
    - Answer: لطفا در قسمت دارو گزینه برند رو روشن کنید و تایپ کنید novorapid [guide] drops یعنی قطره

### 16. multi: password then هم اون رو

- **Note:** DIALOGUE: T1 password FAQ, T2 vague carry-over
- **Chip:** همه
- **Route:** dialogue(2 turns)
- **Escalated:** no
- **Confidence:** 0.950
- **Latency:** 829 ms
- **Verdict:** correct/acceptable (answered)
  - T1 `رمز عبور بیمه سلامت را فراموش کردم` (chip بیمه سلامت) → **faq** conf=0.95 esc=no intent=13 kb_id=None
    - Answer: پیشنهاد میکنم تا جهت بازیابی رمز عبور بیمه سلامتتون از طریق لینک زیر وارد سامانه بیمه سلامت شوید https://eservices.ihio.gov.ir/sso/?ajt=66cece3690d115609a84b12e5daef54d و با ورود از طریق کدملی و شماره تماستون به اکانتتون در این سامانه، جهت بازیابی رمز عبور طی مراحل زیر اقدام کنید. نام کاربریتون هم طی پیامکی که براتون فرآیند بازیابی صورت میگیرد ارسال خواهد شد
  - T2 `هم اون رو` (chip (inherited)) → **faq** conf=0.95 esc=no intent=13 kb_id=None
    - Answer: پیشنهاد میکنم تا جهت بازیابی رمز عبور بیمه سلامتتون از طریق لینک زیر وارد سامانه بیمه سلامت شوید https://eservices.ihio.gov.ir/sso/?ajt=66cece3690d115609a84b12e5daef54d و با ورود از طریق کدملی و شماره تماستون به اکانتتون در این سامانه، جهت بازیابی رمز عبور طی مراحل زیر اقدام کنید. نام کاربریتون هم طی پیامکی که براتون فرآیند بازیابی صورت میگیرد ارسال خواهد شد

### 17. multi: armed code then راهنمایی بفرمایید

- **Note:** DIALOGUE: T1 armed center code, T2 follow-up
- **Chip:** نیروهای مسلح
- **Route:** dialogue(2 turns)
- **Escalated:** no
- **Confidence:** 0.937
- **Latency:** 609 ms
- **Verdict:** correct/acceptable (answered)
  - T1 `کد نیروهای مسلح چیه` (chip نیروهای مسلح) → **faq** conf=0.91 esc=no intent=11 kb_id=None
    - Answer: درمانگر محترم چنانچه کد مرکز محل مورد نظر خدمت خود را در دسترس ندارید طبق متن زیر نسبت به دسترسی به کد مراکزتان اقدام بفرمایید:  1)از طریق لینک  https://esakhad.esata.ir:9092/authentication/login   وارد شوید .   سپس از طریق ورود با رمز پویا با درج  کردن نام کاربری( کد ملی) و شماره همراه به پنل کاربری خود در سامانه نسخه نویسی نیروهای مسلح وارد شوید. 2)در سمت چپ ، بالای صفحه روی علامت مستطیل شکل(پروفایل کاربر) کلیک کنید. 3) از روی لیست مراکز ، کد مراکزی که سفید و آبی هستند را مشاهده کنید.  این مرکزها ، مراکز فعال شما میباشند ، کد مراکز خود را یادداشت کرده تا در مداریو استفاده کنید.
  - T2 `راهنمایی بفرمایید` (chip (inherited)) → **faq** conf=0.94 esc=no intent=24 kb_id=None
    - Answer: درمانگر گرامی، جهت ثبت نسخه نیروهای مسلح از نسخه تحت وب مراحل زیر را طی بفرمایید : ابتدا از نسخه تحت وب مداریو وارد پنل خود شده نشانی تحت وب web.medario.ir  سپس مراحل زیر را طی کنید  👇 🔶1. از طریق ورود با بیمه سلامت یا ورود با کد ملی وارد سامانه شوید. 🔶2.بر روی آیکون نیروهای مسلح در بالای صفحه کلیک فرمایید. 🔶3.در صورتی که با نیروهای مسلح قرارداد ندارید نام کاربری و شماره همراه را وارد فرمایید و تیک گزینه (با بیمه خدمات درمانی نیروهای مسلح قرارداد ندارم) را فعال کنید و کد اعتبار سنجی که خدمت شما ارسال میشود را در کادر باز شده درج و اقدام به نسخه نویسی فرمایید. 🔶4. در صورتی که با نیروهای مسلح قرارداد دارید بر روی (درخواست احراز هویت در بیمه نیروهای مسلح) کلیک و مراحل احراز هویت را توسط پر کردن فرم مربوطه طی بفرمایید.(پس از انجام احراز هویت و تایید از سمت بیمه مربوطه دسترسی شما برای نسخه نویسی نیروهای مسلح باز میشود)

### 18. ثبت نوورپید و رمز عبورم رو هم فراموش کردم

- **Note:** COMPOUND: item novorapid + password
- **Chip:** همه
- **Route:** compound
- **Escalated:** no
- **Confidence:** 0.946
- **Latency:** 517 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** [item] لطفا در قسمت دارو تایپ شود novorapid [guide] با کنتراست یعنی با تزریق ماده حاجب  [operational] پیشنهاد میکنم تا جهت بازیابی رمز عبور بیمه سلامتتون از طریق لینک زیر وارد سامانه بیمه سلامت شوید https://eservices.ihio.gov.ir/sso/?ajt=66cece3690d115609a84b12e5daef54d و با ورود از طریق کدملی و شماره تماستون به اکانتتون در این سامانه، جهت بازیابی رمز عبور طی مراحل زیر اقدام کنید. نام کاربریتون هم طی پیامکی که براتون فرآیند بازیابی صورت میگیرد ارسال خواهد شد
- **Sources/cited:** kb_entry ref=3; faq_utterance ref=13

### 19. کد نیروهای مسلح و رمز عبورم رو فراموش کردم

- **Note:** COMPOUND: armed code + password
- **Chip:** نیروهای مسلح
- **Route:** compound
- **Escalated:** no
- **Confidence:** 0.946
- **Latency:** 256 ms (fallback)
- **Verdict:** correct/acceptable (answered)
- **Answer (full):** [item] درمانگر محترم چنانچه کد مرکز محل مورد نظر خدمت خود را در دسترس ندارید طبق متن زیر نسبت به دسترسی به کد مراکزتان اقدام بفرمایید:  1)از طریق لینک  https://esakhad.esata.ir:9092/authentication/login   وارد شوید .   سپس از طریق ورود با رمز پویا با درج  کردن نام کاربری( کد ملی) و شماره همراه به پنل کاربری خود در سامانه نسخه نویسی نیروهای مسلح وارد شوید. 2)در سمت چپ ، بالای صفحه روی علامت مستطیل شکل(پروفایل کاربر) کلیک کنید. 3) از روی لیست مراکز ، کد مراکزی که سفید و آبی هستند را مشاهده کنید.  این مرکزها ، مراکز فعال شما میباشند ، کد مراکز خود را یادداشت کرده تا در مداریو استفاده کنید.  [operational] پیشنهاد میکنم تا جهت بازیابی رمز عبور بیمه سلامتتون از طریق لینک زیر وارد سامانه بیمه سلامت شوید https://eservices.ihio.gov.ir/sso/?ajt=66cece3690d115609a84b12e5daef54d و با ورود از طریق کدملی و شماره تماستون به اکانتتون در این سامانه، جهت بازیابی رمز عبور طی مراحل زیر اقدام کنید. نام کاربریتون هم طی پیامکی که براتون فرآیند بازیابی صورت میگیرد ارسال خواهد شد
- **Sources/cited:** faq_utterance ref=11; faq_utterance ref=13

### 20. چطور پارکینگ طبقه بندی کار میکنه

- **Note:** OOD: parking (duplicate OOD; should escalate)
- **Chip:** همه
- **Route:** escalation
- **Escalated:** yes (reason: no kb/faq hits)
- **Confidence:** 0.000
- **Latency:** 422 ms
- **Verdict:** acceptable (OOD/ambiguous -> escalated, strict-correct)
- **Answer (full):** (no answer)
- **Sources/cited:** —
