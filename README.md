# Understand Your Health Insurance

**Try it:** [huggingface.co/spaces/animesh1986/understand-your-health-insurance](https://huggingface.co/spaces/animesh1986/understand-your-health-insurance),
a free Hugging Face Space (public since 2026-12-03).

Choose your health insurance policy from a list (type of policy, insurer, product), or upload its policy
wording, and ask in plain words. Every answer is built only from that document, cites the exact clause,
and has every amount, date, duration and percentage checked against it. When the document does not
answer, the answer says so.

> Explains what your policy document says. Not legal or financial advice.

## What it does

* **11 policy wordings of 10 Indian insurers** can be chosen from the list (see "Sample documents"); each
  is offered only after checking how the app reads it into clauses, and only as the very file that was
  checked. The app shows its UIN, to be matched with the UIN on your policy schedule: another version of
  the same product can have other terms. Any other wording can be uploaded as a PDF; a scan is read by OCR.
* **Every sentence of an answer cites its clause**, and the full text of each clause cited is shown below
  the answer. Amounts are worked out by a calculator and the end of a waiting period by a date tool: the
  language model computes nothing.
* **Every sentence is checked without a model**: its numbers, amounts, durations, quotations and clause
  numbers must be in the clauses it cites. A sentence that fails is shown with a warning, never removed.
* **For a question about cover**, the answer ends with the waiting periods, exclusions and limits found.
* **Hindi, Bengali, Marathi and Telugu**: the question is translated into English, the answer is written
  and checked in English, then translated, with the document's English kept beside each quotation.
* **Your document**: an uploaded PDF is deleted as soon as it is read; its text stays only in your
  browser tab's session. The question and the clauses found are sent to the language model provider named
  under the answer (Hugging Face Inference Providers, or Groq's free tier if those fail); no paid model is
  used on the Space. The app logs and keeps nothing of your document or your questions.

## What it does not do, and where it can be wrong

* It explains what the wording says; it does not say whether a claim will be paid, and it is not legal
  or financial advice. Your own sum insured, plan and dates are in your policy schedule, not the wording.
* It reads only the clauses it finds for the question; a condition elsewhere can be missed.
* The checks catch a number, period, quotation or clause number that is not in the clause cited. They do
  not catch every wrong word or a condition left out: measured answers that passed every check were still
  found, on reading, to be weaker or to cite a wrong clause in their list of conditions (see
  `heldout_claude.json` and the National questions below).
* A translation is checked for its numbers, citations, quotations and script, not for its meaning. A
  sample in each language was read before the language was added: the Bengali by Animesh, the Hindi,
  Marathi and Telugu by Claude, less surely than a fluent reader would.
* A scanned PDF read by OCR can have misread words, numbers and clause numbers; the app says so when it
  loads one.

## How well it works

Measured with the real model chain on questions written for measuring only (details below, under each
file): 124 of 150 answers passed on `heldout_new.json` (2026-11-27), and 15 of 16 on `heldout_claude.json`
(2026-12-01). Both sets were then used to fix the app, so they are no longer held out, and a fair measure
of the published version needs new questions. The 611 tests (`pytest -q`, offline, no keys) passed on
2026-12-03.

## How it was built (the development record)

This app was written by Claude (Anthropic's AI assistant) with Dr. Animesh Sinha Roy, who set the rules,
ran the tests and every measurement with the language models on his own computer, read the Bengali, and
published it. What follows is
the record of what was built and measured, in the order it was done; dates are when a change was made.

### The parts

Tested offline (`pytest -q`, no keys, no network):

* `calculator.py`: the only place where an amount is worked out (the model never computes a number).
  Exact decimal arithmetic, `percent_of(1, 500000)`, Indian digit grouping (5,00,000), and the working
  in words ("1% of 5,00,000 = 5,000").
* `checks.py`: [traceground](https://pypi.org/project/traceground/) 0.2.0, used as it is, plus the
  checks an insurance answer needs that traceground does not make:
  * a number must be in the passage the sentence cites, not only somewhere in the document (another
    plan's co-payment passes traceground);
  * durations are compared in months or days: "24 months" for "2 years" is right, "3 years" for
    "2 years" is wrong (traceground reports the first and does not check the second);
  * a clause reference in the answer ("under clause 4.3", "clause C.I.3", "clause III.A.1.2") must be
    the cited passage's, or a heading above it, or appear in the cited passage, in the rest of the clause it
    is part of (a long clause is several passages: SBI's C.1 is pages 8 and 9), or in the question;
  * amounts of money are compared by value: "₹6 lakh" must be 6,00,000 in the cited passages;
  * every number the calculator was given must be in the document or the question;
  * clause numbers in the passages are hidden from traceground, which otherwise accepts "6%" because a
    passage starts "6.2 Expenses ...";
  * every date in the answer must be the person's own date, a date in the cited passages or a result of
    the date tool, and the date tool must be given the person's date and a period the document gives;
  * a sentence must not say how much a claim will get ("would pay the full amount", "paid in full",
    "fully covered", "subject only to the 10 lakh limit"), unless the clause it cites says those words:
    the clauses set limits (room rent, sub-limits, co-payment, deductible) and only the insurer decides
    a claim (added on 2026-11-30, after two answers about SBI Arogya Supreme said a 4 lakh bill would be
    paid in full);
  * "whichever is less" (or lower, higher, earlier ...), or the same in other words ("the lowest of",
    "the lower of"), must be in a clause the sentence cites, in either form: SBI's room rent limits "1% of
    base Sum Insured OR Single private Air-Conditioned room OR At actuals" were explained as "whichever is
    less", and in a later answer as "the lowest of three things" (2026-11-30). The held-out runs above were
    made before these two;
  * traceground's "argument" finding is dropped for a calculator call whose every input is a number of
    the passages, the question or an earlier result: it took "1% of 10,00,000" (SBI's room rent limit)
    for a misread of the question's "10% co-payment", the digits shifted by a power of ten (2026-11-30).
    A call with an input from nowhere ("0.03" for the question's "0.3") is still reported, by both checks;
  * a period (30 days, twelve months) in a sentence whose cited passages give no period of that kind, when
    another passage gives it, is reported as cited to the wrong passage; until 2026-12-01 such a period went
    unchecked ("within 30 days" cited to Bajaj's rest-cure exclusion, `heldout_claude.json` c12);
  * a sentence that names a topic of the question ("donor") and cites only passages that name none of the
    question's topics, when one or two other passages name it, is reported as citing a clause about
    something else (the organ donor's condition cited to Tata AIG's ambulance cover, c09; added on
    2026-12-01). Common words ("policy", "covered", "hospital", "taken") are no topics. The passages of
    one clause count as one, as the app shows them (since 2026-12-03: National's 4.2 is two passages, and a
    right sentence on hernia citing the first, where "Hernia" is not, was flagged);
  * traceground's self-contradiction ("does not give X ... then gives it") is dropped where the sentence
    that "gives it" says it is a different benefit: "The only daily cash benefit it has is a different one:
    ... a parent staying with your minor insured child" (c12, a correct answer that the warning failed);
  * a note (not a warning): a named benefit or condition ("domiciliary hospitalisation") in a sentence
    that the clauses it cites do not name. `eval_answers.py` counts these notes, to measure the check
    before it ever becomes a warning.
* `dates.py`: the date tool. From the date the person's cover has been continuous since and a waiting
  period as the document gives it (24 months, 3 years, 30 days), it works out the last day of the period,
  counting the start date as day 1 (24 months from 1 March 2025 end on 28 February 2027). The model never
  works out a date; every answer that uses the tool says that the dates assume continuous cover and that
  the exact last day is for the insurer to confirm.
* `units.py`, `money.py`: durations (in English) and amounts of money, also with the Hindi and Bengali
  scale words ("₹5 लाख", "₹5 লাখ"); digits must be 0–9 for now (not ५ or ৫).

* `llm.py`, `session.py`, `check_llms.py`, `hf_models.py`: the model chain and per-visitor sessions from
  the earlier projects. Gemini's free tier and any paid model are never used on the public app, because
  users' documents can hold personal and health information.

* `reader.py`: reads a policy PDF into passages, each one clause (or one table) with its full clause
  reference as the document numbers it (`C.I.3`, `III.A.1.2`, `4.1.1`), its path of headings, its pages
  and the plans it applies to when the wording says so ("Only Applicable for Gold & Senior Citizen
  Plans"). Running headers and footers are removed, a clause or table that goes on to the next page stays
  one passage, lists that restart at 1 inside a clause are not read as clauses, and a blank form or
  specimen schedule is marked as a template, never as the user's policy. A page printed in two columns
  is read column by column, and a frame drawn around the page is not taken for a table. Tested on
  synthetic PDFs numbered in the three styles of the sample wordings, in two columns and in a frame.

* `ocr.py`: reads a scanned PDF (pages that are pictures, with no text in the PDF) by OCR, into the same
  clauses and tables as a PDF with text. It uses the Tesseract that PyMuPDF has built in, with
  Tesseract's English language file (`python fetch_ocr_data.py` downloads it into `tessdata/`: 4 MB, kept
  only if its SHA-256 is the expected one). Before the OCR, coloured and light grey print is darkened,
  light print on dark boxes is made dark on white, a page scanned a little askew is turned level, and the
  ruled lines of tables are found in the picture and drawn back as lines, so that the reader finds the
  tables. A page printed in two columns is read one column at a time, because Tesseract read lines of
  both columns as one where the gap between them is narrow. A few usual misreadings are corrected ("|."
  for the Roman "I.", "meansthe" for "means the"); a number as read is never changed, except that HDFC
  ERGO's label "Def 11" read as "Defii" is made "Def 11". Since one heading number may be misread, on a
  scanned page the reader accepts a heading one number further on than the next, reads "l." as the
  Roman "I.", and "II." right after clause 10 as "11.". The app reads uploads this way, only their pages
  without text, and shows its progress page by page; every passage from such a page is labelled "read
  by OCR: check against the page", and the message after loading names those pages and says that OCR
  can misread words, numbers and clause numbers. A page took 5.1 to 9.3 seconds on average on the
  computer it was measured on (more for two columns). The listed wordings are PDFs with text and are not
  read by OCR.
* `eval_ocr.py`: measures how scans are read. It makes a scan of listed wordings (each page a grey
  picture at 200 dots per inch, saved as JPEG and turned by up to 1.2 degrees, as from a copier), reads
  it by OCR, and compares it with reading the PDF's own text: how many of the text's clause numbers the
  scan has, and how many of the numbers in those clauses are in the same clause of the scan. The OCR was
  tuned on four wordings (`python eval_ocr.py`). On 2026-11-28 they kept 406 of their 474 clause numbers
  (305 on 2026-11-27, before the tuning): Go Digit 117 of 117, HDFC ERGO Medisure 108 of 112, Star Red
  Carpet 92 of 110 and SBI Arogya Supreme 89 of 135 (the last two are printed in two columns; SBI's
  heading "F. WAITING PERIOD" is white on a white page, so no scan shows it). Four other wordings were
  held out (`python eval_ocr.py --held-out`): measured before the tuning and after it, and not looked
  at in between. They kept 317 of 597 clause numbers before and 321 after: UIIC Individual Health 142
  of 142 both times, Bajaj Health Guard 94 of 149 both times, ManipalCigna ProHealth Prime 81, then 85,
  of 188, and Star Comprehensive none of 118 both times. So the tuning fixed what it was tuned on and
  little else: on a scan, a heading number that OCR misreads or loses still puts the clauses after it
  under another number, or none. Of the numbers in the clauses kept, 1,303 of 1,352 (tuned set) and
  1,373 of 1,540 (held out) were in the same clause of the scan. The scans are made on each computer,
  and a run on another computer gave counts a few apart (2026-11-27, Windows: 316 of 474 against 305).
  So an answer about a scanned wording can name the wrong clause or quote a misread number; the app
  says so when it loads a scan.

* `translate.py`: the app in Hindi, Bengali, Marathi and Telugu, the four largest mother tongues of India
  in the Population Census 2011 (table C-16, Office of the Registrar General & Census Commissioner,
  India). The question is translated into English (its numbers must come through unchanged, or it is not
  answered), the answer is made and checked in English, and the checked answer is translated, sentence by sentence;
  a quotation from the wording is shown translated, with the document's own English after it in
  brackets, marked as the original (মূল: "..."), so that the sentence reads in the language and the words
  can be checked against the document (until 2026-11-30 the English came first, with the translation in
  brackets: Animesh found the sentences did not read as Bengali). Each translated sentence is checked without a model: every citation, clause number and
  quotation is there, the numbers are the same (the digits of the Indian scripts read as 0-9), and it is
  in the language's script, with no ordinary English words left. A sentence that fails twice is shown in
  English, with a note saying that no translation of it passed the check. The check
  cannot catch a word translated wrongly ("covered" for "not covered"), so a sample in each language was
  read before the language was put in the app (by whom: see `eval_translate.py`), and the line under every
  translated answer says what was checked and what was not.
* `ui_text.json`, `ui_text.py`: the app's own words in each language, written once and never by a model:
  the warning after a sentence that failed a check, the line under the answer, the messages before an
  answer (no question, a date that cannot be read, the limit per hour), the labels of the question's
  part of the page, and the sentences the app itself writes into an answer (the heading "Conditions and
  exclusions found:", "None found in the clauses searched for this question." and the answer when no
  passage matches), so that
  they read the same in every answer: a model wrote the heading three ways in three Bengali answers.
  Written by Claude, with the words of `glossary.json`; Animesh read the Bengali (78 entries on
  2026-11-29, 9 more on 2026-11-30 with five of them corrected by him, and the two warnings of the
  checks above on "how much will be paid" and "whichever is less" on 2026-11-30, and the warning of the
topic check on 2026-12-01); the line "None found in
  the clauses searched for this question." (until 2026-11-30 "None found in the document.", which said more
  than the app knows: it reads only the clauses found for the question) and the five added the same day for
  the progress of an answer (the "Ask" button while it works, the line under it, and the three steps:
  translating the question, writing and checking the answer, translating it) were read by him on
  2026-12-03, with three corrections: "হচ্ছে" after each action of the second step, no "এমন" (such) in the
  line of none found, and "…" after the three steps as after the button's (in every language). A
  test keeps the English
  of each entry the same as the English the app shows. The rest of the
  page (the introduction, the privacy note, the list of policies and the messages about a document) is in
  English for now.
* `eval_translate.py`: translates the 12 checked answers of `translation_samples.json` (answers that passed
  every check in the second held-out run, picked by script) into the four languages with the model chain,
  checks every sentence, counts how often the listed word of `glossary.json` was used, and writes a sheet
  with 20 sentences of each language to mark. Runs on 2026-11-28 (DeepSeek-V4-Flash on Hugging Face):
  * the first translated and passed 53, 53, 47 and 46 of the 87 sentences in Hindi, Bengali, Marathi and
    Telugu; the rest came back with nothing readable, because DeepSeek's reasoning counts against a
    reply's tokens and cut the replies off. An answer took 54 to 87 seconds.
  * the second, with more tokens a reply and three batches at a time, translated and passed 85, 84, 85
    and 85. The 2 or 3 left in English in each language were all one of two sentences ("Conditions and
    exclusions found:", and a line of "AYUSH" and a quotation), turned down as not in the language's
    script: most likely by a fault of the check (vowel signs not counted as letters, English in brackets
    counted), fixed since; the rejected text was not kept, so this could not be confirmed (it is kept
    now). An answer took 30 to 45 seconds.
  * the third, with `glossary.json`, translated and passed 86, 86, 87 and 87; the listed word, letter for
    letter, was used for 111 of 120, 120 of 120, 102 of 121 and 112 of 121 terms (most of the rest a form
    changed by grammar, such as Marathi विमा रकमेच्या for विमा रक्कम; some Hindi sentences said क्लेम for
    दावा). The two sentences left in English had "three days" written "3", as the prompt asks: the check
    allows that now. Of the 346 sentences it passed, re-checked from its sheet with the check as it is
    now, 344 pass, one Telugu sentence with two English words left ("nevertheless", "subject") is caught,
    and one Hindi line, whose quotation had come back untranslated, could not be re-checked from the
    sheet. An answer took 21 to 34 seconds.
  Of the first run's sentences to mark, Animesh read the 20 Bengali ones: none changed the meaning (two
  were quotations that had come back untranslated). Claude, the AI assistant that wrote this app, read
  the Hindi (19), Marathi (18) and Telugu (17) ones, less surely than a fluent reader would: none changed
  the meaning; 5, 4 and 1 had an odd word, and the Bengali one named the Sum Insured three ways, which
  `glossary.json` is for. In the app, on 2026-11-30, translating one answer took 28 to 103 seconds, with
  single calls by DeepSeek of up to 67 seconds: `--hf-model openai/gpt-oss-120b:deepinfra` translates
  with another model first (`TRANSLATE_HF_MODEL` in `.env`), so that the two can be compared on these
  answers before the app's default is changed. Compared on 2026-11-30, Bengali only: with DeepSeek first, 87
  of 87 sentences passed in 332 s (28 s an answer; 30 calls by DeepSeek and 4 by gpt-oss-120b after rate
  limits; 66,078 tokens out); with gpt-oss-120b first, 87 of 87 in 199 s (17 s an answer; 34 calls; 10,078
  tokens out). Read by Claude, gpt-oss-120b's Bengali had more errors of meaning that the check did not
  catch: "sixty continuous months" as ছয়টি (six), a "proportional deduction" as a ডিডাক্টিবল (a
  deductible), ভর্তি রোগ (an in-patient illness) for an in-patient. The app's default was not changed. The
  check now also asks for each number from 2 to 99 that the English writes in words: in digits, or (up to
  12) as the language's own word; on the sentences of both runs it flags only "sixty" (as ছয়টি, wrong, and
  as ষাটটি, right but in words, which the prompt asks to be written in digits). The four sample answers
  that ended with "None found in the document." now end with the app's current line (see the file's note). An
  answer is translated in batches of about 500 English characters, several batches at a time
  (`TRANSLATE_WORKERS`); 78 of the 124 passing answers of the second held-out run make more than 3 batches
  (only 2 of the 12 samples do), so at 3 at a time, the default until 2026-11-30, they were translated
  in rounds, one after another.
  `translation_samples_long.json` has 6 of those 78, picked by script, for `--samples` with `--workers`, to
  measure whether more batches at a time are quicker without more rate limits (each one makes the backup
  model translate). Measured on 2026-11-30, Bengali: 356 s (59 s an answer) at 3 at a time, with backup
  models making 8 of 42 calls; 196 s (33 s an answer) at 8, with backup models making 10 of 39. Every
  fallback was a rate limit on both Hugging Face models at once, answered by Groq (gpt-oss-120b). 8 is
  the default since. Read by Claude, the run at 8 had sentences of n25t that the check passed and should
  not have: "is subject to a waiting period" as অপেক্ষার সময়কালকে বিষয় করে, and a sentence whose opening
  clause ("The limit is not split between normal and C-section deliveries") was left out; the check cannot
  see a clause left out. The sheets do not say which model translated a sentence. Since 2026-12-02 a
  translation call with no reply after 40 s (`TRANSLATE_DEADLINE`) is left for the next model of the chain:
  on the Space that day, DeepSeek's translation calls took 24 to 151 s and one Bengali answer 232 s to
  translate (84 s more to answer), while gpt-oss-120b replied within seconds. A batch moved on is translated
  by gpt-oss, with its more frequent slips of meaning (above); the call left behind still runs and counts
  as a Hugging Face call. The measurements above were made without this limit.
* `glossary.json`: one word for each of 29 insurance terms and four plain words (rupees: টাকা, not রুপি;
  document: নথি, as in the app's own words; covered: কভার, after a translation wrote আচ্ছাদিত, covered
  with a cloth; discharged: হাসপাতাল থেকে ছুটি, after one wrote ছাড়ার পর, which reads as leaving; all
  2026-11-30) in each language, given to the model with every
  translation. No official list was found for any of the four languages, so the words are chosen as plain
  and common, not as official: the Hindi, Marathi and Telugu ones by Claude; the Bengali ones proposed by
  Claude and confirmed by Animesh, with two added after: "policy schedule" (2026-11-29, after a
  translation called the Schedule তালিকা, a list) and "clause" (2026-11-30: ক্লজ, Animesh's choice over
  ধারা, which also names a section of an Act). The English term follows an insurance term in brackets the
  first time (not "rupees", "document", "covered" or "discharged"). "contestable" (প্রশ্ন তোলা, not
  প্রতিদ্বন্দ্বিতাযোগ্য) and "discharged" came from Animesh's marks of the DeepSeek sheet of 2026-11-30:
  no sentence of the 20 changed the meaning; five needed their word order rebuilt (two of them were
  gpt-oss-120b's, which answered after DeepSeek's rate limits); two ended with "." for "।", which the app
  now puts right in Hindi and Bengali. For "covered", Animesh found কভার and বিমার আওতায়
  both right; Claude kept কভার, the word of the কভারেজ the answers already use. The
  runs above had the first 26.
* `agent.py` also leaves out a conditions part that says only that none was found, when the question is
  not about cover (such as how to port a policy), where that part is not asked for.
* `search.py`: finds the passages that answer a question: a word search (BM25) and sentence embeddings
  (fastembed, on the CPU) fused, as in project 2; a clause the question names ("clause C.I.3",
  "Excl02") comes first; `limits()` searches the exclusions, waiting periods and sub-limits separately,
  so that an answer about cover always sees them; `definitions()` finds the definitions of the words the
  question uses. Kept in memory only, and blank forms are never searched. `python eval_search.py`
  measures it on the sample wordings with the questions in `search_questions.json`.

* `agent.py`: the question → search → answer → check → at most one repair (LangGraph, as in project 2).
  The model gets the passages found, the definitions of the words used and, every time, the closest
  exclusions, waiting periods, sub-limits and co-payments, each with the headings above it. Its tools:
  the calculator (all arithmetic), the date tool (when a waiting period ends), `search_document` (search again in a policy's words) and
  `read_clause` (read a clause a passage refers to, or a whole section such as a list of exclusions;
  a section too long for one reply comes with the references of the parts left). Every sentence must cite a passage given; an answer
  about cover ends with "Conditions and exclusions found:"; "the document does not say" only after
  looking again; advice ("you should", "your claim will be paid") is flagged, and so is a sentence that
  says how much will be paid. A sentence that still
  fails after the repair is shown with its warning. If the repaired answer fails more checks than the
  first, or is empty, the first is shown instead; a reply cut off at the length limit is flagged. Code never changes a word of the answer (it only
  moves a citation written after the full stop to before it). `python ask.py <pdf> "question"
  --out answers.txt` runs it from the terminal on a sample wording (the passages and the question go to
  the model provider, so not on a personal policy).

* `app.py`: the web page (Gradio). Choose a listed policy or upload a policy PDF (up to 3 documents; the
  same file twice is refused; a scanned PDF is read by OCR when `tessdata/` is there), ask a question, and
  read the answer. With more than one document, "Ask
  about" chooses one of them, or each of them with one answer for each. "Covered continuously since"
  (optional) is the date the waiting periods are counted from. While a policy is prepared or an answer
  written, the button says so and cannot be pressed again, and a progress bar shows the step. Then read
  the answer with the full text of every clause it
  cites (its headings and list items on their own lines, tables as tables, a clause split into several
  passages shown whole under one number, a web address broken over two lines of the PDF joined), the
  calculator's working and
  a warning after any sentence that failed a check (one per sentence for each kind of problem; the count
  of problems under the answer is the count of warnings shown). "Language" chooses English, Hindi, Bengali, Marathi or
  Telugu for the question and the answer (`translate.py`); the English question is shown above the
  answer, and the clauses cited stay in the document's English. A question written in another script than
  the language chosen is not answered: the app asks for its language to be chosen. (With English chosen, a
  model asked in Hindi answered in Hindi, where the checks made for English do not apply.) An uploaded PDF is deleted as soon as it is read; its
  passages stay only in that browser tab's memory, until "Remove my documents" or 2 hours without a
  question. Gradio's usage statistics are switched off. `python app.py` runs it on this computer
  (http://127.0.0.1:7860).
* `catalogue.py`: the list to choose from. A wording in `documents.json` is offered when it has a
  "checked" date and its PDF is in `documents/`; the app shows its UIN, asks the person to match it with
  the UIN on their policy schedule, and refuses a file whose UIN is not the one listed. Each listed
  wording is read and embedded once when the app starts, so choosing one does not read the PDF again.
  The dropdown shows the product's name, and the UIN is shown on its own line under it.
* `eval_answers.py`: the whole agent on the 23 questions in `answer_questions.json` (sample wordings,
  real model chain): does each answer cite the right clause, contain the right facts, cite the waiting
  period or exclusion that limits the cover, use the calculator where an amount is worked out, use the
  date tool and give the right date for the 3 questions with a start date, and, for the 3 questions the
  documents do not answer, say so without drawing its own conclusion. Writes every
  answer in full to `results/`. The prompt was tuned on these questions.
* `test_questions.json`: 66 held-out questions, written after the tuning, for measuring only
  (`python eval_answers.py --questions test_questions.json`); a failure there is reported, not tuned away.
  21 (x01-x21) were written by the app's author and test what the tuning set does not: calculations over
  days and both eyes, a document that contradicts itself, figures that differ between wordings (a
  moratorium of 8 years in one, 60 months in another), a premise the document does not support,
  plan-specific limits, and a date. 15 more were written by a person in his own words without looking at
  the app or the wordings, and each is asked of all three wordings (p01d-p15u). Each records the exact
  sentences of the wording its right answer rests on, and the working of each amount and date; the
  results are reported for each author separately.
* `heldout_new.json`: a second held-out set, for measuring only: 30 more questions written by the same
  person in his own words, each asked of five wordings no earlier question file used (150 in all), with
  the right answers taken from the clauses. Each question is marked by how new its topic is (a topic of
  p01-p15, partly new, or new), and the results are reported for each group separately. The right answers
  were checked against the clauses by the AI assistant that wrote them, not by the question writer.
  Measured on 2026-11-27, with DeepSeek-V4-Flash-0731 writing 147 of the 150 answers: 124 of 150 passed
  (new topic 63/75, partly new 18/20, a topic of p01-p15 43/55). 20 of the 26 failures were warnings of the
  app's own check, 15 of them on sentences that were correct. The check was then changed because of those 15,
  so this set is no longer held out: a later run on it measures questions the app has been fixed against. And
  on 2026-11-30 the reader was changed after checking how it reads these five wordings (see "Sample
  documents"): SBI's and Star Red Carpet's clause numbers changed in places, so a run now would not be
  the run above. The answering instructions changed on 2026-11-30 too: a part of a clause that shortens,
  lifts or ends its waiting period or limit is to be said with it, and what applies instead where the
  clause says (two answers about SBI's waiting periods had left such parts out), and the line when no
  condition applies was reworded. On 2026-12-01 they changed again: when a table gives more than one limit
  for the case asked (per person and per policy period), every one is to be given (an answer on Star Red
  Carpet's 10 lakh floater gave 2,75,000 per person and left out 4,50,000 per policy period). All the
  measurements so far, `heldout_claude.json`'s included, were made before it.
* `heldout_claude.json`: 16 questions on the ten wordings listed on 2026-12-01 (one or two each), written by the AI
  assistant that built the app, so not independent: it had read these wordings and may have asked what it
  knows the app handles. To keep that down, the questions were written and saved on 2026-12-01 before
  anything was looked up, as a person would ask about their own policy; the right answers were then taken
  from the clauses, and none was dropped. Three were written as ones a wording may not say: two are not in
  their wording, and the third is (Bajaj Health Guard covers treatment within India only). One more turned
  out not to be answered (Digit's wording does not mention mental illness). For measuring only
  (`python eval_answers.py --questions heldout_claude.json`). Animesh read the sheet of right answers
  and found them right. Measured on 2026-12-01, with DeepSeek-V4-Flash-0731 and its HF backup gpt-oss-120b
  (6 of the 42 calls): 15 of 16 passed (3 of 3 of those written as ones a wording may not say). The failure
  (c12) was a warning of the app's own check on a correct sentence ("does not give a daily cash amount for
  each day you yourself are in hospital", followed by the only daily cash it has, for a parent staying with
  a child). Reading the answers found what the tests did not: two passing answers (c09, c12) cite a wrong
  clause for a condition in their list of conditions (the organ donor's condition to the ambulance cover,
  the 30-day waiting period to the rest-cure exclusion), which the check did not catch; and two cited
  passages are read wrongly (see "Sample documents"). The reader and the check were changed on 2026-12-01
  because of these four (the three changes to the check above, and the two reading fixes in "Sample
  documents"), so this set is no longer held out either: a later run on it measures questions the app has
  been fixed against, and a fair measure needs new questions.
* `check_questions.py`: checks a question file against the wordings before any model is asked: every
  basis sentence is in the document, every cited clause exists, every working gives its value. With
  `--sheet results/review_sheet.md` it writes a sheet for a person to confirm each right answer against
  its clause, and `results/review.txt` for the verdicts (one line per question).

`tests/test_traceground_baseline.py` pins what traceground 0.2.0 does on insurance wording, so a change in
traceground shows up as a failing test. `python demo_checks.py` shows the checks on a right and a wrong
answer.

## The Hugging Face Space (deployed as a private Space on 2026-12-02, public since 2026-12-03)

Three scripts prepare it; they are run from the author's computer, and nothing is published by anyone else:

* `upload_documents.py --dataset NAME/health-insurance-wordings`: puts the listed wordings (eleven since
  2026-12-02) into a PRIVATE Hugging Face dataset, only if every one in `documents/` is the very file that was checked
  (`documents.json` records its SHA-256 since 2026-12-01); it stops if the dataset is public. The insurers'
  PDFs are never on GitHub or among the Space's files.
* `space_documents.py` (in the app): on the Space, at start, downloads them from that dataset
  (`DOCUMENTS_DATASET`, read with the secret `DOCUMENTS_TOKEN`, else `HF_TOKEN`), keeps each only if it is
  the checked file, and fetches the OCR language file. A wording that cannot be had is not listed;
  uploading still works. Everywhere, a listed wording is offered only if its file is the checked one
  (catalogue.py), and `fetch_documents.py` says "NOT THE CHECKED FILE" for any other.
* `deploy_space.py --repo NAME/understand-your-health-insurance --documents NAME/health-insurance-wordings`:
  uploads a whitelist of the app's files with a generated Space card and pinned requirements, after a scan
  for API keys and a pip check of the Space's install (as for project 2's Space); `--settings` sends
  HF_TOKEN, GROQ_API_KEY and DOCUMENTS_TOKEN from `.env` as Space secrets, never OPENAI_API_KEY or
  GOOGLE_API_KEY, and the limits as variables (150 Hugging Face calls a day, 40 questions an hour per
  visitor).

## Run the tests

```
pip install -r requirements-dev.txt
python fetch_ocr_data.py
pytest -q
```

Without `python fetch_ocr_data.py`, the 6 tests that run the OCR itself are skipped.

## Sample documents

`documents.json` lists 17 public policy wordings from 14 insurers, with the insurer, product, type of
policy and UIN. The app offers only those whose reading has been checked, which have a "checked" date:
so far eleven: two Arogya Sanjeevani wordings and United India's document with three plans (2026-11-23),
SBI General Arogya Supreme, Star Senior Citizens Red Carpet, Tata AIG MediCare Premier, HDFC ERGO
my:Optima Secure and Bajaj Health Guard (2026-11-30), each asked 30 held-out questions on 2026-11-27
(22 to 27 of 30 passed), and New India Mediclaim and HDFC ERGO Medisure Super Top Up (2026-11-30, asked
5 questions each on 2026-12-01: see below), and National Insurance's National Mediclaim Policy
(2026-12-02: see the end of this section). Red Carpet, Tata AIG and Medisure carry the date 2026-12-01:
their reading changed that day (B33 below), and the passages it changed were checked against the PDFs. Checking their reading found five places where a passage carried a wrong clause
number, now fixed in `reader.py`: SBI's second list of definitions ("II. SPECIFIC DEFINITION", whose "I"
was printed apart from its title) and its major illness definitions had all been definition 55; a line of
references ("C.3 HIV/AIDS Cover, C.4 ...") had been taken as clause C.3; Star's definitions after "1. It
needs ongoing ..." had been clause 1.1; and Star's list of ombudsman offices, under a title in spaced
capitals, had been clause 4.31; and SBI's complaints procedure and ombudsman offices, under an unnumbered
"GRIEVANCE REDRESSAL PROCEDURE" on a coloured band, had been clause H.D.3 Portability (found in an answer
in the app). On 2026-11-30 the other eight were read and checked the same way. Two more fixes came of
it: Niva Bupa's "... or Section" | "4.5 (Modern Treatments)." (a reference broken over a line) had made
conditions of 4.6, 4.7 and 4.13 into clauses 4.5 and 4.11, and its "6.3. 30-day waiting period" (a title
starting with a number) had been part of 6.2; ManipalCigna's lines of references that go on from the line
before ("..., D.I.12 Outpatient Expenses," | "D.I.13 Daily Cash ...") had been headings. Niva Bupa
ReAssure 3.0, New India Mediclaim and HDFC ERGO Medisure Super Top Up then seemed to read correctly;
`reading_questions.json` has 5 plain questions for each of the last two (written by Claude, not held out):
asked on 2026-12-01, 10 of 10 passed, citing the clause each names, and both are listed since. Niva Bupa's
were not asked: that day its address gave a new version of the wording (62 pages instead of 38, UIN
NBHHLIP27059V022627 instead of NBHHLIP26047V012526, numbered differently), whose General Terms are a
two-column table ("Simplified for you"): the clause headings in its cells are not read as headings, and
pages 34 to 41 read as clause 5.2.7; "4.12. e-Consultation" (a title in small letters) is missed. It is
not listed. The other five are not listed either: Star Comprehensive uses lettered parts both above
and below its numbered exclusions (III.A, 1 to 35, III.B; and III.1.A), and its Personal Accident
exclusions read as part of exclusion 35; Care Supreme reads an exclusion "3. Obesity" as section 3;
Aditya Birla Activ One sets its terms in two-column tables, and an appendix reads as part of E.2.19;
ManipalCigna's D.II.6 heading comes joined to a table heading from the other column; ICICI Elevate has
clause numbers running over many pages, not yet looked at. A few labels are coarse but not wrong: HDFC ERGO's specific definitions
carry their section (A.1.2), not their own "Def." number; Tata AIG's disclaimer for B32 and B33 is under
B33. Two reading errors in listed wordings were found on 2026-12-01 in the answers to `heldout_claude.json`
and fixed the same day: HDFC ERGO Medisure's "II. Specific Exclusions" (26 exclusions, among them the 10%
co-payment above age 80 and the aggregate deductible), after exclusions 1 to 18 with no "I." in that
section, had been read as part of exclusion D.18 Maternity, and is now D.II.1 to D.II.26; and in Star Red
Carpet's limits tables for a floater sum insured (2.J and the modern treatments in 2.K), whose column titles
each span two columns (limit per person, limit per policy period), the titles had been shown over the wrong
columns ("All other major surgeries" over the cancer limits): a merged title over a row of sub-titles is now
given under each column it spans. The 16 wordings were read before and after each fix: the first changed
only Medisure; the second changed only tables with such a two-row heading (in Red Carpet, Tata AIG's
wellness table, and two unlisted wordings, ManipalCigna and Star Comprehensive). On 2026-12-02 an upload of
National Insurance's National Mediclaim Policy on the private Space showed four more: its sections "1 RECITAL
CLAUSE" ... "9 TABLE OF BENEFITS" (a number, no dot, a title in capitals; no "3" heading) were not read, so
everything after definition 7.52 (grievances, the table of benefits, the appendices) was part of it; its
"Appendix I" ... "IV" were not sections; "1. Cost of the organ ..." inside clause 3.1.5 opened a numbered
level that held 3.1.6 to 3.3.1; and its lists set in two columns (the specified diseases in 4.2, the day
care procedures) were read across both columns, line by line. All four are fixed; the 16 wordings read
the same before and after, except ABHI's appendix (no longer part of E.2.19) and its two-column "Simpler
version" pages, now read column by column. That upload was an older version of the wording (UIN
NICHLIP21049V032021, 21 pages). The one listed is the "NMP Wordings" file under Downloads on the product's
page (UIN NICHLIP25036V082425, 19 pages, numbered differently: "1 PREAMBLE", definitions 2.1 to 2.56, ...,
"7. REDRESSAL OF GRIEVANCE", then the table of benefits and Annexures I and II). Reading it the same day
showed five more problems, all fixed: its "3. BENEFITS COVERED UNDER THE POLICY", "4." and "6." have a full
stop after the number where "1", "2" and "5" have none, so they were not read as sections (the sub-limits
went under definition 2.56, and section 6's title was part of exclusion 5.35); its sub-limits 3.1 to 3.8
(room rent, fees, pre- and post-hospitalisation) are rows of a table with the number alone in the first
cell, now each its own clause (only in a table of at most three columns outside an annexure: a wider
table's values need its column titles, as in New India's modern treatments, which stay whole); its footer,
"Page 5 of 19" set inside the address line on pages 1 to 8 but on a row of its own on pages 9 to 19, was
kept in the last passage of each of pages 1 to 8; in 4.2 the lists of the one-year and two-year waiting
periods, each under its own title in one block of two columns, were read as one list, so the one-year
list's right column (Mastoidectomy, Tympanoplasty) and the 90-day list's (Cardiac conditions) came after
the two-year list's left one; and when 4.2 was split into two passages, the title "iii. Two years Waiting
Period" and its first disease ended the first, and the other diseases began the second. Its own text jumps from "b." to "d." in the
two-year list; that is as printed. The 16 other wordings were read before and after: the only change is where
passages are split, in United India's V.B.5 and in Star Comprehensive's II.12 (unlisted), where a title
such as "iii. Procedure for reimbursement of Claims" now starts the passage with its items; every line is
under the same clause, in the same order. `reading_questions.json` has 5 plain questions for National
(r16i to r20i), written by Claude after these fixes, so they test them and are not held out. Their first
run (2026-12-03, DeepSeek-V4-Flash-0731, one answer by its HF backup gpt-oss-120b): 4 of 5 passed, every
answer right and citing the right clause. The failure (r18i, hernia: two years) was the check's warning on
a right sentence (see the topic check above, changed because of it). One pass was weaker than it looked:
r17i (a heart condition) named "Hypertension and related complications", not the list's "Cardiac
conditions", both 90 days; r17i now also needs "cardiac". Rerun the same day, both failed, and both
answers were right: r18i on its own test (it must not say "one year" or "90 days", and it quoted 4.2 a),
"90 days/ one year/ two year/ three years"; that test was removed from both), r17i on the app's warnings.
Two warnings were real: a sentence with no citation in its first answer, and "the first policy with us"
(the wording's "us") in its second. Three were false and are fixed in the check: a quotation of "Pre-
Existing Diseases", which the wording breaks over two lines at the hyphen before a capital; "clause
4.2.f.i" for list i. under item f) of the cited clause 4.2 (the wording writes "4.2.f).i"); and the "4.2"
in that label, taken as a figure not in the cited passage. Two questions on the private Space the same day (cataract in
English, room rent in Bengali) were answered right, and showed two more faults, both fixed: in National's
table of benefits, "In Built Features" is one cell beside six rows, and the five rows under the first (organ
donor, ambulance, HIV/AIDS and mental illness, morbid obesity and refractive error, reinstatement) were read
with no label; a label of words merged down the first column of a two-column table is now given on each
row (the only other change in the 16 wordings: in both Arogya Sanjeevani wordings, "Time limit of 24 hrs
shall not apply ..." is now under "Hospitalisation Expenses", as printed). And a quotation with words left
out ("The Company shall indemnify the Medical Expenses ... as per Section 4.2.f.iii") was flagged though
each part is in the cited clause, in order: the clause number in it hid it from the first comparison. `python fetch_documents.py`
downloads them into `documents/`, which is never committed: they are the insurers' documents. For each
file it reports the UIN the file itself prints against the UIN in the list. `python inspect_documents.py` reports how PyMuPDF reads them (pages
without text, running headers and footers, clause numbering styles, tables). `python reader.py` reads
every PDF in `documents/` and writes `documents/reader_report.txt` and a `.passages.jsonl` next to each
PDF.

## License

AGPL-3.0 (see LICENSE), because the project uses PyMuPDF, which is licensed under the AGPL.
