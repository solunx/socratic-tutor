Ik heb de hele repo doorgelopen (`knowledge/`, `verify/`, `core.py`, `policy.py`, `gateway/app.py`, `llm.py`, `evals/` en de nieuwste sim-run `sim/runs/nli_dual_llm_phase19`).

Hieronder eerst de **fact-check op het voorstel dat je kreeg**, daarna de volledige analyse op **RAG, verificatie, tutor-gedrag, modulariteit** en een **concrete SOTA-roadmap voor jouw RTX 3090**.

---

## 1. Check op de diagnose & het voorstel over `diagnose_verify.py`

### Punt 1 — `<think>`-lek in `llm_refute_queries()`: **Klopt 100%**
De exacte bug zit in `knowledge/verify.py`:

```155:171:knowledge/verify.py
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 96, "think": False},
        }
        ...
        msg = (data.get("message") or {}) if isinstance(data, dict) else {}
        text = (msg.get("content") or msg.get("thinking") or "") or ""
```

In Ollama's `/api/chat` moet `"think": False` **top-level** staan (zoals al wél goed staat in `knowledge/contextual.py:225` en `verify/neutral_fallback.py:107`), niet in `"options"`. Daardoor dacht Qwen3.8 alle 96 tokens op in `msg["thinking"]`, bleef `content` leeg, en gingen de Engelse denkstappen via de fallback de zoekindex in.

Twee extra bugs op dezelfde plek:
- Val bij lege `content` **nooit** terug op `msg.get("thinking")` voor zoekvragen.
- In `knowledge/verify.py:95-97` vuren alle matchende regexes in `_REFUTE_SUBS` achter elkaar zonder `break`, wat kapotte queries oplevert zoals `"EV Boost kan ook zonder er zonneproductie is"` en `"EV Boost kan"`.

### Punt 2 — "Optie B: force-false zodra top-5 een premise heeft met `C >= 0.75`": **Klopt NIET — dit introduceert juist zware fouten**
Je eigen `diagnose_verify.py`-output bewijst dit direct op **vier** cases:

1. **`boost_requires_sun` (de case die Optie B zou moeten oplossen):** de `C >= 0.75`-hits in de top-5 hebben CE-scores van **`-3.80` en `-4.19`** (anti-relevant) en `[ce#4]` (*"De live wetten zijn eco, EV Boost zonder import en EV Boost met import"*) weerlegt de claim niet eens echt. Het echte tegenbewijs uit `ems.md` (*"Boost 's avonds en 's nachts blijft de packs leegtrekken..."*) **zat helemaal niet in de top-6**. Optie B beloont dus een toevallige NLI-fout op een zwakke premise.
2. **`boost_no_6a_same` (geldige claim):** scoort **`8/8` high-contra (`C=0.975..0.9995`, inclusief `ce#0`)** omdat mDeBERTa elke Eco-zin over 6A als contradictie ziet. Met Optie B wordt deze geldige claim keihard **false reject**.
3. **`running_300w` (100% ware regel):** heeft vier keiharde entailments op `ce#0..ce#3` (`E=0.987..0.999`), maar één verouderde zin op `ce#7` uit *"Vervangen pogingen"* scoort `C=0.829`. Door `verify/nli.py:776` (`if best_contra_s >= high_c: best_label = "contradiction"`) **overschrijft één oude zin op rank 7 vier `E=0.999`-matches op rank 0–3**.
4. **`stationary_6a` en `running_300w` (dual) — allebei 100% waar:** worden nu al **ten onrechte gedowngraded van `true → unverified`** (`nli_ce_blocks_keep_true`) omdat `best_entail_s` een zin op rank 1 of rank 4 kiest (`E=0.9990` vs `E=0.9971` op rank 0), en de harde `CE_MAX_RANK=0`-gate dat vervolgens blokkeert.

**Conclusie:** Het probleem zit niet in `rank=0` vs `rank=5`. Je bent aan het **overfitten met drempel-schuifjes** op een onderliggend architectuurprobleem: een klein 279M single-sentence XNLI-model (`mDeBERTa-v3-base`) proberen te laten optreden als harde scheidsrechter bovenop een 27B LLM.

---

## 2. RAG-analyse (`knowledge/`) — Doc-bias, bugs en de weg naar SOTA

Jullie hebben de goede richting al te pakken (hybrid sparse+dense, RRF, cross-encoder rerank, Docling PDF-loader, Anthropic-style contextual enrichment). Maar onder de motorkap zitten duidelijke **doc-bias**, **schaalbaarheidsbugs** en **complexiteits-stapeling**:

### Wat nu fout zit of bias introduceert
1. **Verborgen doc-bias in `knowledge/chunking.py:199-280` (`structural_rank_bonus`)**:
   - Chunks krijgen strafpunten voor tijdstempels (`HH:MM`, tot `-4.0`), `mermaid`/`xychart` (`-3.0`), tabellen (`|` ≥ 10, `-1.5`), en woorden als `"voorbeeld"`/`"scenario"` (`-1.5`).
   - Dat is zichtbaar geschreven om de tijdlijn-walkthroughs in `ems.md` weg te drukken. Op andere bronnen (wetenschappelijke papers met resultatentabellen zoals `arxiv_be_ems_2026.pdf`, medische protocollen, roosters, financiële docs) straft dit juist kernfeiten af.
   - Zelfde probleem in `knowledge/turn_evidence.py:30-37` (`_is_bulky_prompt`), waar letterlijk frases uit eerdere EMS-runs staan (`"discharging packs"`, `"het belangrijkste verschil"`).
2. **Sparse search is geen echte BM25 en herleest alles per query (`knowledge/local_docs.py:162-245`)**:
   - Elke `search_local()`-call leest alle docs en draait `split_into_chunks()` opnieuw, zonder IDF-weging en met een reeks magische gewichten (`+1.5`, `+2.0`, `+4.0`, `-5.0`).
3. **Drie concrete bugs in `knowledge/dense.py`**:
   - **PDF-blind:** `_docs_fingerprint()` (`dense.py:144`) controleert alleen `.md` en `.txt` — niet `.pdf`. Nieuwe/gewijzigde PDF's triggeren geen herindexering.
   - **VRAM-risico op RTX 3090:** `dense.py:76` kiest hard `cuda` zodra beschikbaar, zonder `KNOWLEDGE_DENSE_DEVICE`, zonder free-VRAM-check en zonder OOM-fallback (terwijl `rerank.py` en `nli.py` die wel hebben).
   - **Pure-Python cosine loop** over een in-memory lijst: niet persistent, niet schaalbaar voor andere agents.
4. **Contextual enrichment mist 85% van lange docs (`knowledge/contextual.py:77-86`)**:
   - `_doc_window` geeft alleen de eerste 8k + laatste 4k tekens mee. Voor een 117 KB document als `ems.md` ziet het model het hele middenstuk niet bij het schrijven van chunk-context.
5. **Platte chunking zonder hiërarchie of parent-child**:
   - Alleen de dichtstbijzijnde heading wordt meegenomen (`## heading`), niet het pad (`# H1 > ## H2 > ### H3`). En retrieval-chunks zijn gelijk aan generatie-chunks, waardoor randvoorwaarden in aangrenzende zinnen worden afgesneden.

### Wat écht SOTA en 100% generiek is (2025–2026)
- **Echte persistente Hybrid Store (1 backend voor alle agents):** **SQLite + FTS5 (BM25) + sqlite-vec** óf **LanceDB** / **Qdrant (embedded/local)**. Nul infrastructuur-overhead, milliseconden zoektijd, schaalt naar tienduizenden chunks, en direct bruikbaar door andere agents.
- **Sterkere meertalige retriever:** Vervang `multilingual-e5-small` (118M, 384d) door **`BAAI/bge-m3`** (sterk op NL+EN, 8192 context, dense + sparse weights) of **`Qwen3-Embedding-0.6B` / `multilingual-e5-large-instruct`**. Houd **`BAAI/bge-reranker-v2-m3`** als stage-2 reranker — dat is een topkeuze. (Via ONNX/int8 op CPU of met 1.5 GB VRAM-budget op GPU).
- **Small-to-Big (Parent-Child) + hiërarchische breadcrumbs:** Indexeer kleine chunks (~300–500 tokens) met volledig heading-pad (`H1 > H2 > H3`) + optionele contextual prefix (gegenereerd uit *doc-samenvatting + omliggende sectie*, niet alleen head+tail), en retourneer de **parent-sectie** (of chunk + buren ±1) aan de LLM/verifier.
- **Schrap `structural_rank_bonus`, `_REFUTE_SUBS` regex-hacks en `focus_tokens` harde `-5.0` straffen.** Laat BM25 + dense + BGE-reranker het werk doen, aangevuld met één nette, optionele **query-rewrite / HyDE / sub-query** stap met top-level `think: false` en JSON-schema.

---

## 3. Verificatie-analyse (`verify/`) — Waarom de huidige NLI-laag knelt

Kijk naar de complexiteit die in `verify/` is gegroeid:
- `verify/nli.py` (860 regels) + `verify/api.py` (635 regels) + `verify/neutral_fallback.py` (350 regels) + `verify/decompose.py` (240 regels) + `core.py` postcheck + `eval_gold_claims.py` (dat een **andere** beslisboom gebruikt dan productie!).
- En nog steeds faalt `mDeBERTa-v3-base` op simpele Nederlandse zinnen:
  - *"Boost 's avonds en 's nachts blijft de packs leegtrekken..."* vs *"EV Boost heeft te maken met batterijen leegtrekken naar de auto"* → **`E=0.0077` (neutral)**.
  - *"Onder 6 A blijft een stilstaande auto uit"* vs *"Een stilstaande auto start niet onder 6 A..."* → **`E=0.0017` (neutral)**.
  - *"Dit is EV Boost, geen Eco..."* vs 8 Eco-zinnen → **`8/8 C=0.9995`**.

**Waarom gebeurt dit?**
1. **Single-sentence NLI is het verkeerde paradigma voor technische documenten.** Een regel en zijn scope/modus staan vaak verspreid over sectietitel + 2–3 zinnen.
2. **Twee tegenstrijdige waarheidsbronnen:** een 27B model dat de context snapt, wordt overschreven door een 279M model op één losse zin via ~10 gestapelde env-drempels (`ENTAIL_T`, `CONTRA_T`, `HIGH_CONTRA`, `CE_MAX_RANK`, `CE_MIN_SCORE`, `MULTI_PREMISE`, `MULTI_AGG`, `DUAL_PATH`, `THIN_PENALTY`, `CASCADE`).
3. **`eval_gold_claims.py` meet niet wat productie doet:** `_predict_label()` gebruikt eigen if/else-regels (`weak`, `ce_floor=-8`, `c >= 0.5`) i.p.v. `verify.api.reconcile_llm_claim` of `core._judge_turn`.

### SOTA-alternatief voor `verify/` (simpeler, nauwkeuriger, generiek)
- **Document-/evidence-bag verificatie i.p.v. losse-zin XNLI:**
  - Geef de **top-5 rerankte passages als één evidence-bag** aan één gestructureerde verifier:
    - **Optie A (beste op jouw RTX 3090 met `qwen3.8:27b`):** Gebruik Ollama **Structured Outputs** (`"format": <JSON Schema>`, niet alleen `"format": "json"`, met `"think": False` top-level). Laat het model per atomaire claim teruggeven: `{claim, verdict: "supported" | "contradicted" | "not_in_evidence", quote, scope_ok}`. Verifieer in Python enkel mechanisch of `quote` letterlijk in de evidence-bag voorkomt.
    - **Optie B (dedicated klein verifier-model voor herbruikbare `verify/`-service):** **`Bespoke-MiniCheck-7B`** (of `MiniCheck-Flan-T5-Large`, speciaal getraind op document-level groundedness met FActScore/AggreFact SOTA — alleen let op: MiniCheck is primair Engels, dus test eerst op je NL+EN gold-claims tegenover `qwen3.8:27b`!).
- **Gebruik mDeBERTa (als je het houdt) hooguit als snelle pre-filter/router, niet als veto.** En maak **één** gedeelde `verify_claim(claim, passages)`-functie die zowel door productie (`core.py`) als door `eval_gold_claims.py` wordt aangeroepen, zodat je eval altijd exact je productiepad meet.
- **Versterk je gold-eval tegen kleine-corpus-bias:** Jullie hebben al 3 goede domein-sets (`ems_shared`, `heliogate`, `arxiv_be_ems_2026` — 32 claims totaal). Breid dat uit naar 100+ claims verspreid over **minstens 5–6 echt verschillende documenttypen** (bv. juridisch/beleid, medisch/biologie, handleiding met tabellen, academische PDF, code-docs) in zowel NL als EN, inclusief samengestelde claims en subtiele getal-/negatiefouten.

---

## 4. Tutor-gedrag zelf (los van de RAG) — Bevindingen uit `nli_dual_llm_phase19`

Ook als je RAG straks 100% klopt, heeft de tutor zelf nog 5 duidelijke gedragsproblemen die in de nieuwste phase19-transcripts direct zichtbaar zijn:

1. **`scrub_false_approval` sloopt echte antwoorden — zelfs de setup-beurt (`policy.py:775`, `core.py:2542`):**
   - In `partial_understanding__ems_ev_boost_under_parent__seed1` (setup-beurt, r.337) is de **hele openingsvraag van de tutor vervangen door één zin**: `"Dat kan ik op basis van de bron niet bevestigen."` — zonder vraag!
   - Waarom: de tutor opende beleefd met `"Goed, ..."`, `_APPROVAL_OPEN_RE` matcht `^goed\b`, en als de zin lang was of de judge `uncertain` zei, knipte de scrubber de openingszin weg en plakte een robotische disclaimer terug.
   - Zelfde robot-opener verschijnt op **meta-commentaar** (*"Je blijft op de 300 W-vraag hangen"* → *"Dat kan ik op basis van de bron niet bevestigen."*, r.263) en op **ware claims** (r.61, 111, 770, 787).
2. **Hardnekkige vraag-lussen en foutieve verzonnen getalvoorbeelden:**
   - In `partial_understanding__ems_ev_boost_under_parent__seed0` (r.283–330) stelt de tutor **5 beurten achter elkaar** praktisch dezelfde vraag over `"reserve 20%, packs 21%"`. De anti-repeat gate mist dit omdat `G.similarity >= 0.95` veel te strikt is voor kleine herformuleringen.
   - De tutor verzint nog steeds onjuiste getalvoorbeelden (*"In Eco zou de auto op 4 A blijven staan"*, r.117) en onderwijst in `beginner__ems_eco_basics__seed0` (r.685) zelfs de misvatting als waarheid (*"Je zit goed met de kern: 6 A is de extra stroom die de batterij levert bovenop de zon"*).
3. **"Instruction soup" in de main prompt:**
   - Één main-call krijgt nu 7 op elkaar geplakte, deels tegenstrijdige instructieblokken (`system_prompt.md` + `base policy` + `judge_directive` + `thread_directive` + `focus_policy_line` + `_evidence_discipline` + `SOURCE EVIDENCE`). `system_prompt.md` zegt *"Do not abandon an unanswered question"*, terwijl `thread_directive` zegt *"DROP your current line for good"* en `judge_directive(uncertain)` dwingt naar een ja/nee-verduidelijkingsvraag.
   - Bij een 27B model werkt **één enkelvoudig, kort, eenduidig turn-plan** (1 gekozen pedagogische zet: bv. `CONFRONT_MISCONCEPTION`, `SCAFFOLD_HINT`, `ADVANCE_APPLY`, `REVEAL_AND_CHECK`, `FOLLOW_LEARNER`) véél beter dan 6 conflicterende regels in één `reason`-string.
4. **Teveel LLM-calls per beurt + blinde zij-calls:**
   - Eén beurt kan nu 4 tot 7 seriële LLM-calls doen (`classify` → `llm_refute_queries` → `judge` → opt. `neutral_fallback` → `main` → `repair`/`reframe`/`concede`).
   - En de zij-calls (`_reframe`, `_concede_reply`, `_empty_reply`) krijgen nog steeds **geen `SOURCE EVIDENCE`** mee en zien maar 500 tekens van `policy.reason`, waardoor juist dáár hallucinaties ontstaan.
   - `classify` + `judge` kunnen prima **één enkele gestructureerde analyse-call** worden (1 call i.p.v. 2–3, met JSON Schema).
5. **Je sim-leerling (`sim/student.py`) stuurt optimalisatie de verkeerde kant op:**
   - De huidige sim-leerling is deterministisch en **leest de vraag van de tutor niet echt** (vandaar zinnen als *"Je vroeg net over bewering"* en oplopende `off_target_streak`).
   - Gevolg: je bouwt steeds meer pleisters (`thread_directive`, `dead_probe`, `reframe=loop`, `claim_clarify`) voor gedrag dat vooral door de niet-luisterende sim wordt veroorzaakt.
   - **SOTA:** Bouw een **LLM-leerling** in `sim/` (die echt antwoordt op de tutor vanuit een persona + expliciete lijst misvattingen/kennislacunes) en evalueer gesprekken met een **pedagogische rubric** (LearnLM / SocraticBench-stijl: *geeft niet te vroeg weg, pakt exact laatste bericht op, ontmantelt misvatting via tegenvoorbeeld, escaleert tijdig naar korte uitleg bij vastlopen, blijft feitelijk trouw aan bron, klinkt menselijk*).

---

## 5. Modulariteit & afplitsbaarheid (voor toekomstige agents)

Je doel (*"rag en gateway later hergebruiken door andere agents en proper afsplitsen"*) is heel gezond, en `knowledge/api.py` + `verify/api.py` zijn al een goed begin. Dit zijn de concrete koppelingslekken die je eerst moet opruimen:

1. **Verplaats tutor-specifieke files uit `knowledge/`:**
   - `knowledge/turn_evidence.py` en `knowledge/focus.py` kennen `active_session`, `open_threads`, `gap_card`, `tutor_mod`. Zet die onder `tutor/` (als adapter op `knowledge.api`).
   - Haal alle `TUTOR_*` env-vars (`TUTOR_KNOWLEDGE_DIR`, `TUTOR_EVIDENCE_WIKI`, `TUTOR_RERANK`, `TUTOR_NLI_HIGH_CONTRA`) weg uit `knowledge/` en `verify/` → alleen `KNOWLEDGE_*` en `VERIFY_*`.
2. **Ontkoppel `verify/` van `knowledge/` en maak één gedeelde LLM-client:**
   - Nu importeren `verify/nli.py` → `knowledge.rerank` en `knowledge.verify`, én hebben `llm.py`, `knowledge/verify.py`, `knowledge/contextual.py` en `verify/neutral_fallback.py` **4 losse Ollama HTTP-implementaties** (waardoor de `"think": False`-bug kon ontstaan).
   - Maak één piepkleine gedeelde `llm_client` (ondersteunt Ollama native `/api/chat` + OpenAI-compatible endpoints, met top-level `think`, JSON Schema `format`, timeouts en metrics) en injecteer die waar nodig. Dan kun je straks ook moeiteloos al je andere modellen testen.
3. **Maak `gateway/app.py` (nu 1230 regels) écht agent-agnostisch:**
   - Nu staat `if agent != "tutor": raise HTTPException(400, ...)` op 6 plekken en kent de gateway interne tutor-state (`T.load_state`, `lobby`, `subjects`, `resume_reused`, `last_tutor_question`).
   - Definieer een klein `AgentProtocol` (`turn()`, `stream_turn()`, `bootstrap()`, `reset()`) + `AgentRegistry`, en laat de gateway enkel auth, SSE, thread-opslag en routing doen. Expose daarnaast `/api/v1/knowledge/retrieve` en `/api/v1/verify/claim` als herbruikbare service-endpoints.
4. **Breek de circulaire driehoek `core.py` (2600 r.) ↔ `tutor.py` (3500 r.) ↔ `policy.py` (876 r.):**
   - Pas doen als je gaat afsplitsen, maar houd als streefstructuur aan:
     - `packages/llm_client/`
     - `packages/knowledge/` (ingest + hybrid store + rerank)
     - `packages/verify/` (claim decomposition + evidence-bag verification)
     - `packages/gateway/` (auth + multi-agent HTTP/SSE shell)
     - `agents/tutor/` (state, Socratic policy, prompts, adapter op `knowledge` & `verify`)

---

## 6. Aanbevolen aanpak (prioritaire volgorde voor RTX 3090 + `qwen3.8:27b`)

1. **Direct (snelste winst, hoogste betrouwbaarheid):**
   - Fix `"think": False` top-level in `knowledge/verify.py` (en haal alle Ollama-calls samen in 1 client met Ollama **JSON Schema** `format`).
   - Pas **Optie B niet** toe. Vervang in plaats daarvan de losse-zin mDeBERTa veto-logica door **evidence-bag verificatie** (met `qwen3.8:27b` + JSON Schema + verbatim quote-check, of test ernaast `Bespoke-MiniCheck-7B`), en laat `eval_gold_claims.py` exact dezelfde code aanroepen als productie.
   - Fix de 3 directe bugs: `dense.py` PDF-fingerprint + device/VRAM-guard, en `scrub_false_approval` (nooit vuren op setup/meta/openingswoorden als `"Goed,"` die een vervolgvraag inleiden, en nooit een hele beurt leegvegen).
2. **RAG naar echt SOTA & generiek (nul doc-bias):**
   - Vervang de in-memory keyword-loop + `structural_rank_bonus` door een persistente **BM25 + Dense (`bge-m3` of `e5-large`) + `bge-reranker-v2-m3`** pipeline met **Parent-Child chunks** en heading-breadcrumbs.
   - Fix `contextual.py` zodat lange documenten een doc-samenvatting + lokale sectiecontext krijgen i.p.v. head+tail.
   - Breid de gold-eval uit naar 5–6 uiteenlopende domeinen (NL+EN, 100+ claims) zodat je zeker weet dat je nergens op `ems.md` overfit.
3. **Tutor-pedagogiek echt goed krijgen:**
   - Voeg `classify` + `judge` samen tot **1 gestructureerde call**; geef elke overblijvende repair-call de evidence mee; en vereenvoudig de main-prompt tot **1 duidelijke pedagogische move per beurt** i.p.v. 6 op elkaar geplakte directives.
   - Bouw een **LLM-leerling + pedagogische rubric-eval** in `sim/` zodat je het echte Socratische gesprek meet (niet een script dat niet luistert), en gebruik die straks ook om je andere lokale modellen eerlijk naast `qwen3.8:27b` te benchmarken.
4. **Daarna schoon afsplitsen:**
   - Verplaats `turn_evidence.py`/`focus.py` uit `knowledge/`, verwijder `TUTOR_*`-env-lekken, en zet de `AgentRegistry` in `gateway/app.py`.

Als je wilt, kun je aangeven op welk blok je als eerste dieper wilt ingaan (bijv. exact ontwerp van de nieuwe `knowledge`+`verify` pipeline, of het herontwerp van de tutor-turn-loop / Socratic policy, of de multi-agent gateway-structuur) — dan werk ik dat concreet voor je uit. (Voor het daadwerkelijk aanpassen van bestanden kun je overschakelen naar Agent mode.)


---

## Progress log (fixes applied)

### 2026-12-15 — Batch 1 (dual-query hygiene)

**Files:** `knowledge/verify.py`

| Neon point | Change |
|------------|--------|
| `<think>` leak / `think` in `options` | `llm_refute_queries`: top-level `"think": False` (same as `contextual.py`); never use `message.thinking` for search queries; empty content → `[]` |
| Broken `_REFUTE_SUBS` multi-match | Apply **one** substitution only (longest patterns first); cleaner NL (`kan alleen als er X is` → `kan ook zonder X`); drop truncated heads |
| English thinking in query pool | Meta-line filter; EN meta-queries only when claim is not Dutch |

**Verify (diagnose):** refute_queries for boost_requires_sun are clean NL. CE rank still 7→5, `force_false_unlocked=False` — dual alone does not surface pack/no-import as top CE (architecture limit of sentence-NLI + rank gate; not fixed by query hygiene).

**Explicitly not done (Neon agrees):** Optie B multi-premise force-false on C≥0.75 without CE quality — would false-reject valid claims (`boost_no_6a_same`).

### 2026-12-15 — Batch 2 (scrub + dense)

**Files:** `policy.py`, `knowledge/dense.py`

| Neon point | Change |
|------------|--------|
| `scrub_false_approval` wipes setup / `Goed,` discourse | `_APPROVAL_OPEN_RE` no longer matches bare `goed\b`; only `goed zo` / `goed.` / `goed!`. Scrub skipped if no remainder (never leave only robot disclaimer). Meta phrases (`je blijft`, `je vroeg`, …) skipped. |
| dense PDF-blind fingerprint | `_docs_fingerprint` includes `.pdf` / `.markdown` so PDF add/change triggers rebuild |
| dense hard CUDA / VRAM | `KNOWLEDGE_DENSE_DEVICE=auto\|cpu\|cuda` + free-VRAM guard (`KNOWLEDGE_DENSE_MIN_VRAM_MB`, default 512) before GPU load |


### 2026-12-15 — Batch 3 (evidence-bag)

**Files:** `verify/evidence_bag.py` (new), `verify/api.py` (`check_claim` hook)

| Neon point | Change |
|------------|--------|
| Evidence-bag + quote check | Optional stage `VERIFY_NLI_EVIDENCE_BAG=llm\|1`. Ollama JSON `{decision, quote, confidence}` with top-level `think: false`. Decisive labels **require** verbatim quote ∈ bag (whitespace-normalized). Ungrounded → `not_in_evidence`. |
| CE-rank trap | Grounded bag support/contra sets `best_ce_rank=0` so reconcile is not blocked by sentence-CE rank on a distractor. |
| Soften unsafe NLI | Bag `not_in_evidence` + NLI high-contra on rank>0 → soften to neutral. |
| Default | Off — unit tests stay offline; enable for gold/sim/live. |

**Tests:** `tests/test_evidence_bag.py`, `tests/test_scrub_approval.py`, `tests/test_dense_fingerprint.py`


### 2026-12-15 — Batch 4 (Neon dual-signal + doc-bias)

Phase20 lesson: bag with forced `best_ce_rank=0` ignored CE quality → gold 87.5%, FRC=12.
Neon was right: never let a decisive verifier override without relevance signal.

| Neon point | Change |
|------------|--------|
| Evidence-bag dual-signal | `VERIFY_NLI_BAG_CE_MIN` (default **-2.0**): grounded bag support/contra only forces when `best_ce_score ≥ floor` (or CE unavailable). Below floor → `evidence_bag_blocked_ce`, optional soften to neutral — **no** rank=0 override. |
| `structural_rank_bonus` doc-bias | **Default OFF** (`KNOWLEDGE_STRUCTURAL_BONUS=0`). Timestamp/table/example penalties hurt papers/protocols. Opt-in only. |
| `turn_evidence` EMS phrases | Removed `"discharging packs"`, `"het belangrijkste verschil"` from bulky markers — generic instructional markers only. |

### Neon checklist (status)

| # | Item | Status |
|---|------|--------|
| 1 | dual-query `think` top-level + refute regex hygiene | **done** (batch 1) |
| 2 | Reject Optie B (multi-premise force-false on C≥0.75 alone) | **done** (policy: never shipped) |
| 3 | `scrub_false_approval` discourse / empty-turn | **done** (batch 2) |
| 4 | dense PDF fingerprint + device/VRAM | **done** (batch 2) |
| 5 | evidence-bag + quote check | **done** (batch 3) + dual-signal (batch 4) |
| 6 | gold eval = production `check_claim` | **done** (A+B) |
| 7 | Remove structural_rank_bonus / tutor phrase bias | **done** (batch 4, default off) |
| 8 | Persistent hybrid store (real BM25/FTS5 + dense) | **done** (batch 6: FTS5 sparse; dense already persistent) |
| 9 | Parent-child / hierarchical chunks | **done** (batch 7) |
| 10 | Tutor: single pedagogical move; merge classify+judge | **done** (batch 9) |
| 11 | LLM-student sim + pedagogical rubric (not scripted non-listener) | **started** (batch 5: llm student + heuristic rubric; expand rubric with LLM judge later) |
| 12 | Package split / AgentProtocol | **done** (batch 8: tutor_adapters/ + agents/protocol) |

**Recommended next (Neon §6):** item **11** (LLM-student) so further tutor/sim metrics measure real dialogue; or **8** (store) for scale. Do **not** resume threshold-tuning on ems.md.


### 2026-12-15 — Batch 5 (LLM-student + minimal rubric)

Neon §4.5 / §6 item 11 started:

| Piece | Detail |
|-------|--------|
| `sim/llm_student.py` | Optional learner that **reads tutor_last**, stays in persona, uses sheet knows/half/misconceptions. `SIM_STUDENT=llm` or `--student llm`. Fallback to scripted on LLM failure. `think: False` top-level. |
| `sim/rubric.py` | Offline heuristic rubric: responds_to_tutor, low_meta_deflection, no_empty_loop, tutor_sources. Batch mean in report + `rubric.json`. |
| `sim/runner.py` / `tools/sim_run.py` | Student selector + `--student script\|llm` + rubric in summary. |

Scripted curriculum still available (default). Compare runs: same personas/seeds with `--student script` vs `--student llm` and compare `rubric.mean_overall` + `mean_meta_deflections`.


### 2026-12-15 — Batch 6 (Neon #8 persistent sparse store)

Multi-agent framing: sparse index is knowledge-layer only (no tutor imports).

| Piece | Detail |
|-------|--------|
| `knowledge/sparse_store.py` | SQLite **FTS5 + BM25**; rebuild + search; generic chunk schema |
| `search_local` | Uses FTS when index ready; falls back to in-process scan (tests / pre-reindex) |
| `tools/knowledge_reindex.py` | Rebuilds sparse after dense |
| Env | `KNOWLEDGE_SPARSE_STORE=1` (default), `KNOWLEDGE_SPARSE_DB=path` |

After pull: `python tools/knowledge_reindex.py` once so FTS exists.


### 2026-12-15 — Batch 7 (Neon #9 parent-child chunks)

Multi-agent: hierarchy lives only in `knowledge.chunking` + index rows.

| Piece | Detail |
|-------|--------|
| `split_into_chunks` | Parents = heading sections (≤2400c); children = leaf chunks; fields `parent_id`, `parent_text`, `level` |
| `apply_parent_expand` | Optional read-time swap child→parent text for LLM context |
| sparse / dense / local_docs | Persist + return parent fields; expand when `KNOWLEDGE_PARENT_EXPAND=1` |
| Env | `KNOWLEDGE_PARENT_CHILD=1` (default), `KNOWLEDGE_PARENT_EXPAND=1` (default) |

After pull: `python tools/knowledge_reindex.py` so sparse/dense pick up parent columns.


### 2026-12-16 — Batch 8 (Neon #12 package split)

| Piece | Detail |
|-------|--------|
| `tutor_adapters/focus.py`, `tutor_adapters/turn_evidence.py` | Session/turn adapters moved out of `knowledge/` |
| `knowledge/focus.py`, `knowledge/turn_evidence.py` | Thin shims (backward-compatible re-exports) |
| `agents/protocol.py` | `AgentProtocol` + `KnowledgeClient` / `VerifyClient` façades |
| `core.py` / `policy.py` | Import from `tutor.*` |
| Env | `KNOWLEDGE_WIKI` preferred; `TUTOR_EVIDENCE_WIKI` still works |
| Tests | `tests/test_package_split.py` — knowledge/verify must not import tutor/core |

Rule: shared RAG (`knowledge`, `verify`) never depends on the Socratic loop. Agents call `knowledge.api` + `verify.api`.


### 2026-12-16 — Batch 9 (Neon #10 single move + merged analyze)

| Piece | Detail |
|-------|--------|
| `tutor_adapters/analyze.py` | One structured call → intent + judge fields (`TUTOR_MERGED_ANALYZE=1` **opt-in**; default off for scripted test stability) |
| `tutor_adapters/moves.py` | Pure move selector + `apply_single_move_to_policy` (`TUTOR_SINGLE_MOVE=1` default) |
| `core.py` | Evidence → merged analyze; fallback classify+judge |
| `policy.py` | Stacked directives replaced by one pedagogical move instruction |
| Moves | CONFRONT / SCAFFOLD / REVEAL / ADVANCE / FOLLOW / CLARIFY / CONTINUE_PROBE |

No domain vocabulary in move rules — only intent/verdict/claim/streak signals.


### 2026-12-16 — Phase-22 CONFRONT discipline (point 1)

| Piece | Change |
|-------|--------|
| `tutor_adapters/analyze.py` | Clear contradiction → claim=false + verdict=incorrect (not soft partial) |
| `tutor_adapters/moves.py` | claim=false OR verdict=incorrect → always CONFRONT; stronger FORBIDDEN-affirm instruction |
| `policy.approval_allowed` | partial/unverified no longer unlocks approval openers |
| `policy.scrub_false_approval` | Also strips "je hebt de kern / you have the core" when claim forbids approval |
| `core.py` | CONFRONT move forces soft_incorrect for surface scrub |

No domain word lists — only verdict/claim/move signals + NL/EN approval surface forms.


### 2026-12-16 — Central llm_client + contextual doc-window

| Piece | Change |
|-------|--------|
| `llm_client.py` | Shared non-stream `/api/chat` with top-level `think:false` |
| `knowledge/contextual.py` | Uses `llm_client`; doc window centers on chunk (mid-doc fix) |
| `verify/neutral_fallback.py` | Uses `llm_client.chat` |
| `verify/evidence_bag.py` | Uses `llm_client.chat_json` |
| Cleanup | Removed `*.bak-pre-r*` and empty `tutor/` package dir (keep `tutor.py`) |


### 2026-12-16 — Scrub multilingual + gold domains + AgentRegistry

| Piece | Change |
|-------|--------|
| `policy.py` | Scrub openers NL/EN/FR/DE via `detect_reply_lang` + `_SCRUB_OPENERS` |
| `tests/test_scrub_approval.py` | EN/FR/DE cases |
| `knowledge/docs/nexus_shuttle_spec.md` etc. | 3 synthetic domains for gold |
| `evals/gold_claims_*.jsonl` | nexus, grid_token, api_ledger, cno |
| `platform/agent_registry.py` | AgentRegistry + default tutor |
| `gateway/app.py` | `/api/agents`, `/api/v1/retrieve`, `/api/v1/verify` |
| `knowledge/api.py` | `retrieve()` alias |


### 2026-12-16 — Gateway AgentRegistry (Neon § multi-agent)

| Piece | Change |
|-------|--------|
| `agentkit/agent_registry.py` | AgentSpec with turn/bootstrap/reset; `require()` |
| `agentkit/tutor_agent.py` | Tutor adapter registers into registry |
| `gateway/app.py` | `_require_agent()` replaces `if agent != "tutor"` |
| | `POST /api/v1/knowledge/retrieve` + `/api/v1/verify/claim` aliases |
| | `GET /api/agents` catalog |

Still later (physical split): move thread/state out of gateway into agent packages.

### Still open (Neon order)

1. Evidence-bag verification (Qwen JSON Schema + verbatim quote-check) instead of mDeBERTa sentence veto
2. `eval_gold_claims.py` must call the same `verify.api` path as production
3. Remove `structural_rank_bonus` / tutor phrases from knowledge ranking (doc-bias)
4. Persistent hybrid store (FTS5/BM25 + dense); parent-child chunks
5. Tutor: single pedagogical move; merge classify+judge; LLM-student sim
6. Package split / AgentProtocol

## Learner-state & catalog audit (2026-12-16)

### Structures (generic — keep)
- Per-concept dimensions (knowledge/retrieval/application/explanation/transfer) + conservative updates
- Open misconceptions with status open/improving/resolved (free-form allowed)
- FSRS-inspired scheduling, prerequisites, activities including MISCONCEPTION_CHECK
- gap_card / open_threads / learner_signal / streaks on active_session
- Pedagogical moves including CONFRONT_MISCONCEPTION

These are domain-agnostic mechanisms. No EMS/fusion rules in the update math.

### Content bias (optional closed set — not required)
- `misconception_catalog.json` entries are mostly **nuclear fusion / zon** (+ a few ai_agents). Seeded from early non-doc / fusion pilots.
- Catalog is an optional id-hint for assessment; free-form misconceptions still work for any subject (EMS, Heliogate, …).
- Do **not** hardcode EMS misconceptions into the catalog for “better scores”; promote only via multi-subject cluster rules if repeated.

### Fixes applied with this audit
- Merged-analyze path: after NLI/bag changes `claim`, **re-derive verdict** (claim=false → incorrect). Prevents partial+false mild path.
- CONFRONT move attaches optional **COUNTER-QUOTE** from evidence_bag / NLI premise (productive-failure style, still generic).

### 2026-12-16 — Scrub v2 (phase-24 soft-praise leak)
| Piece | Change |
|-------|--------|
| `policy._APPROVAL_OPEN_RE` | Also matches `Goed, je hebt…` / `Good, you have…` and `je hebt … scherp/helder` (NL/EN/FR/DE). Bare discourse `Goed, we…` still exempt. |
| `policy._CORE_AFFIRM_RE` | Soft praise of learner *conclusion* (`scherp`, `helder`, `sharp`, `clear`) on first sentence. |
| `tests/test_scrub_approval.py` | Cases for phase-24 pattern + discourse safety under claim=false. |

Goal: when `claim=false` / `verdict=incorrect`, never leave an opener that affirms the learner's wrong conclusion. Domain-agnostic patterns only.

### 2026-12-17 — Bag → finalize polarity (phase-25 root cause)
| Piece | Change |
|-------|--------|
| `verify/evidence_bag.py` | Optional `context` (tutor question) in bag prompt — scope relevance, avoid cross-mode rejects. |
| | Grounded bag decision with conf≥0.7 **overrides** poor sentence-CE rank (quote is the dual signal). Low-conf bag still abstains. |
| `verify/api.py` | `check_claim` / `reconcile_atomic_claims` accept `context`; bag detail propagated on reconcile. |
| `core.py` | `_nli_postcheck(..., context=)` from last tutor question (merged + judge paths). |

Root cause in phase25: sentence-CE ranked eco distractors (score ≪ −2) so bag never forced `false` on the exclusivity misconception; judge then stayed `true`/`unverified` and scrub correctly stayed silent.

### 2026-12-17 — CONFRONT lock (phase-26 gap re-ask)
| Piece | Change |
|-------|--------|
| `tutor_adapters/moves.py` | CONFRONT instruction forbids re-asking a prior curriculum/open-thread gap while the contradicted claim is open. |
| | `apply_single_move_to_policy`: on CONFRONT clears `open_thread_q`, sets `confront_lock`, parks gap q, makes move instruction authoritative. |
| | `claim=false` still beats off-target streak (no FOLLOW_LEARNER while polarity is false). |
| `core.py` gate_repair | When `confront_lock` / move=CONFRONT, repair target is claim-repair + counter-quote cue — not `parked_thread_q`. |
| tests | `test_pedagogical_moves` + `test_confront_discipline` cover lock, quote, streak override. |

Goal: after bag forces `claim=false`, the tutor stays on repairing that claim (what-if from quote) instead of falling back to an older curriculum question (e.g. “lees vs schrijf”).

### 2026-12-18 — Exclusivity keep-true + atomic aggregation (phase-27 leak)
| Piece | Change |
|-------|--------|
| `verify/api.py` `reconcile_llm_claim` | Already: exclusivity surface form → never keep `true` without grounded bag `supported` @ ≥0.85; bag `contradicted` forces false. |
| `verify/api.py` `reconcile_atomic_claims` | **New:** if prior=`true` and any atomic exclusivity claim fails to stay `true` → overall `unverified` (`atomic_exclusivity_blocks_keep_true`). Closes the aggregation hole where single-claim correctly downgraded the atom but overall stayed true. |
| `verify/evidence_bag.py` | `_EXCLUSIVITY_RE` linguistic detector (NL/EN/FR/DE); no domain terms. |
| tests | `test_reconcile_exclusivity_blocks_keep_true_without_bag_support`, `test_reconcile_exclusivity_bag_forces_false`, `test_atomic_exclusivity_blocks_keep_true_aggregation`. |

Goal: shared verify service treats “X only if Y / kan alleen / nur wenn” as strong claims that require grounded support; one counter-example (or absence of support) blocks false approval. 100% generic — no domain vocabulary.
