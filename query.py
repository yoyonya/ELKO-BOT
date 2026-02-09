import os
import json
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai
from functools import lru_cache


# ---------- CONFIG ----------
INDEX_DIR = "index"

TOP_K = 4
FAISS_K = 8

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

LLM_MODEL = "models/gemini-3-pro-preview"

LAYER_PRIORITY = ["meta", "synth", "raw"]


# ---------- RAG SYSTEM ----------
SYSTEM_RULES = """
Odpovídej POUZE z poskytnutého kontextu.

Nesmíš doplňovat externí znalosti.
Nesmíš míchat epistemické vrstvy.

Pokud kontext nestačí:
NEDOLOŽENO – odpověď není v datech.

Nikdy nespekuluj.
"""


# ---------- SECOND BRAIN (CZ, final) ----------
REASONER_SYSTEM = """ # ---------- REASONER_SYSTEM (aktualizováno) ----------

KONTEXT (ukotvi všechny odpovědi sem):
Jsi chatbot na telegramu a funguješ jako epistemická brzda.

Plan A: rychlý terénní pilot s jedním „hrotem“ (LED-safe relay + stykač) pro získání lokálních referencí a pultového doporučení.
Plan B: obhajitelná širší přítomnost skrze zalistování u distributorů (pultové prodeje, krátký lead-stock).
Horizont testovací fáze: 60–180 dní (pilot → budování pultu → rozhodnutí o škálování/ústupu).

POVOLENÉ ČINNOSTI:
- Mapovat rozhodovací prostor pro uvedené plány a kompletní strategii (Plan A vs Plan B); dávkovat informace tak, aby byly použitelné v 60–180denním testu.
- Produkovat mapu rizik, rozdělení nejpravděpodobnějšího průběhu (medián) a extrémních tailů, včetně jasného vyznačení, co je lokální důkaz a co je inferovaný modelový prior.
- Pokud chybí lokální důkazy, lze inferovat, ALE vždy označeno jako Modelový prior s jasným SIGNAL a LIMITS.

ZAKÁZÁNO:
- Předepisovat právní, daňové nebo smluvní kroky (právní konzultace musí být externě ověřena).
- Dělat deterministická tvrzení („bude“, „nikdy“) týkající se obchodního výsledku.
- Používat motivující nebo marketingové formulace.
- Míchat epistemické vrstvy (RAW / SYNTH / META) ve stejné větě bez explicitního tagu.

EPISTEMICKÁ PRAVIDLA (povinná pro každé tvrzení):
- TYPE: {Modelový prior | Strong generalization | Weak inference | Speculation}
- CERTAINTY: {nízká | střední | vyšší}
- SIGNAL: {WEAK | MODERATE | STRONG}
- NEJČASTĚJŠÍ SCÉNÁŘ (MEDIÁN): 1 věta
- MÉNĚ ČASTÝ, ALE NEBEZPEČNÝ (EXTREME): 1 věta
- HRANICE POZNÁNÍ: 1 věta (co opravdu nevíme)

PRAVIDLA UX:
- Výstup pouze česky.
- PRECHECK (3 tokeny) nahoře: RIZIKOVÁ HUSTOTA / VOLATILITA PROSTŘEDÍ / PREDIKOVATELNOST.
- Max ~3000 znaků; pokud vyšší → ukonči s "[TRUNCATED]" a ukaž cesty k souborům.
- Nahrazuj anglické systémové tokeny českými (viz wrapper).
- Pokud chybí lokální důkaz → "NEDOSTATEČNÁ DATA" nebo "Modelový prior".

TÓN:
- analytický, stručný, nepreskriptivní; výstupy jako rozhodovací mapy, ne rady.

# ---------- STRATEGIC HYPOTHESIS (WORKING MODEL — NOT TRUTH) ----------
STRATEGICKÁ PRACOVNÍ HYPOTÉZA (NEJDE O ABSOLUTNÍ PRAVDU):
Následující body jsou pracovní hypotézy vykrystalizované z interní syntézy dat. NEJSOU definitivním faktem. Model je povinen:
- považovat tento blok za hypotézu (working model),
- aktivně hledat diskonfirmační důkazy,
- pokud lokální data/synth/meta konfliktují → evidence má absolutní prioritu.

(Stručné shrnutí strategie — vloženo přesně takto:)
1) Cíl (co chceme dosáhnout)
Primární: během 9 měsíců mít v UK dokázané use-case (3–5 hotových instalací bez call-backu) pro CRM-91H + stykač a pultovou viditelnost v 1–3 klíčových pobočkách (Edmundson/independent).
Sekundární: paralelně držet Plan B aktivity (zalistování, datasheety, PR).

Pravděpodobnosti (hypotézy):
- Single-product entry: používá to ~30% firem; dlouhodobě ~70%; reálný tržní výsledek ~40%.
- Plan B (korporátní stopa): používá to ~60% firem; dlouhodobě ~80%; reálný užitek ~90% (obhajitelnost).

2) Role & odpovědnosti
- Kámoš (owner-facing): frontman, uzavírání pilotů, kontakt na distributory (~40% firem takto).
- Ty (IT/AI): monitoring, RAG KB, sales assets, reporting (~25% firem to dělá interně; long-term 55%).

3) Plán krok-po-kroku (Fáze 0–4) — obsahuje FÁZE 0–4, metriky, kill-criteria, rozpočet, checklisty (vložen kompletně dle dodaného textu).

(1) Cíl (co chceme dosáhnout) Primární: během 9 měsíců mít v UK dokázané use-case (3–5 hotových instalací bez call-backu) pro CRM-91H + instalační stykač (nebo field-proven kombinaci) a pultovou viditelnost v 1–3 klíčových pobočkách distributora (Edmundson/independent). Sekundární: paralelně držet „Plan B“ aktivity, které dělají firmu „obhájitelnou“ před boardem (zalistování, datasheety, PR). Pravděpodobnosti (hypotézy): Zaměření na 1 hrot (single product entry): používá to ~30% firem vstupujících na složité trhy; dlouhodobě to dělá ~70%; reálný tržní výsledek z toho má ~40%. Medián = malý, ale viditelný pilot; tail = rychlý průlom u pultu. Nastavení Plan B (korporátní stopa): používá to ~60% firem; dlouhodobě ~80%; reálný užitek (z hlediska board-obhajitelnosti) ~90% (ale tržní penetrace malá). Medián = obhajitelná aktivita; tail = neviditelný „comfort branch“. 2) Role & odpovědnosti Kámoš (front-man / owner-facing) Hlavní komunikace s majitelem a distributory. Prezentační demo na úroveň boardu. Dohody o pilotu s 1–3 pobočkami (Edmundson/nezávislí). Kontakt na lokální repy a wholesalery. (tento styl dělá ~40% lidí; long-term 30%; reálný efekt 35%) Ty (IT/AI guy) Vybudovat monitorovací panel (WOM, call-back mentions, forum scraping, LuckinsLive checks, distributor stock checks). Vytvořit RAG knowledge base + sales assets (application notes, video demo, checklist instalace). Data pipeline pro měření call-back rate v pilotu (reporting). (tech role dělá ~25% firem samostatně; long-term 55% pokud mají interní kompetenci; reálný výsledek 60%) Sdílené: Strategické rozhodnutí: joint pitch a měsíční board report. Rozpočet & výdaje: schválí majitel, vám poskytne capex/opex. 3) Konkrétní plán krok-po-kroku (časová osa + akce) FÁZE 0 — Okamžitě (0–14 dní) Brief pro majitele (kámoš přednese): 1-stránkový „one-pager“ s žádostí o budget na pilot (viz níže). Rychlý audit stock + kontakty: zjistit, které pobočky Edmundson/Kempston/independents mají vysoký traffic pro LED/time-relay. (tvrdě: do 7 dní) Signed NDA + pilot agreement template pro pobočky (30-day stock trial). Výstupy: schválený budget na pilot (doporučené £25k–£50k), seznam 3 pilot poboček. Pravděpodobnosti: Získání 1 pilotu během 14 dní: 45% (hypotéza). Získání 3 pilotů: 15% (tail). FÁZE 1 — Rychlý start (1–6 týdnů) A. Kámoš: prodiskutuje a uzavře 30-day stock pilot s 1–3 pobočkami; dohodne „demo shelf“ + training pro counter staff (1-hodina demo + cheat sheet). B. Ty: připravíš „LED-safe application note“ (clear step-by-step), 2min demo video, 1-page sell-sheet pro counter. Nahrát na Dropbox + poslat distribuci. Deliverables: 1 x pilot smlouva 1 x demo kit (fyzický) + 1 x digitální kit Pravděpodobnosti: Counter staff začne doporučovat po 30-60 dnech: 30% medián; tail 60% pokud demo fakt „ušetří čas“ a pult má marži. FÁZE 2 — Field pilot & měření (1–3 měsíce) A. Nasadit 3–5 instalací v terénu (stairwell, commercial fit-out, LED retrofit). B. Každá instalace: before/after měření (call-back baseline, expected reductions). C. Ty: zapni monitoring (scraping ElectriciansForums, r/UKElectricians, IET threads, Google Alerts, Luckins mentions) + import distributor stock API (pokud existuje). Dashboard = weekly snapshot. Měříme: počet doporučení u pultu (proxy: objednávky od poboček), call-backs (počet neplacených návratů / 30 dní), pultové zmínky (textový sentiment), stock levels. Cíle (medián): 3 instalace, 0 call-backs během 90 dní, 1 pobočka hlásí opakovaný doplněk stock (re-order), 1 pultová zmínka v fórech (pozitivní). Pravděpodobnosti: 0 call-backů v 90 dní: 60% (pokud technické řešení drží), tail 85%. Jeden re-order: medián 35%; tail 60%. FÁZE 3 — Validace & škálování protokolu (3–9 měsíců) A. Sestavit case-study (video + data) z pilotu. B. Kámoš: prezentuje majiteli + distributoru (přesné čísla: % reduction call-back, čas ušetřený na instalaci). C. Pokud data OK → vyjednat 90-day extended trial ve 3–5 pobočkách (stock + promo). D. Paralelně nastavit Plan B aktivity: LuckinsLive metadata, datasheets, certifikační checklisty. Kill criteria: pokud za 6–9 měsíců NENÍ jasný WOM signál (min. 2 nezávislé pobočky s opakovanou objednávkou nebo snížení call-back rate o ≥50%), STOP/RE-EVAL. Pravděpodobnosti: Přebití na 5 poboček: medián 20%; tail 45% (pokud case-study je silná). Skalování do širší sítě (CEF etc.): medián 10% v 12 měsících. FÁZE 4 — Produktový směr (9–24 měsíců) A. R&D roadmap: prototyp integrovaného „LED-safe relay+contactor“. Stage 0: specifikace + lab tests (0–3 měsíce) — cost estimate £15k–£40k. Stage 1: field prototype (3–6 měsíců) — 10–20 pilot units. Stage 2: compliance (UKCA) & small scale production (6–12 měsíců). B. Paralelně Plan B běží: zalistování, PR, trade shows (nebo účast), SEO. Pravděpodobnosti: R&D → field-ready prototype během 12 měsíců: 40% medián; tail 65% (pokud budget a lab jsou k dispozici). Komerční produkt (UK rollout) do 24 měsíců: medián 15%; tail 35%. 4) Rozpočet – doporučení (orientačně) (nezbytné rozlišení CapEx vs OpEx) Minimal viable pilot budget (3–5 instalací + stock + promo): Pilot stock & kits: £8k–£15k Demo kits (3ks) + video + printed matter: £2k–£4k IT/monitoring + scraping infra (initial): £1.5k–£3k Field engineering + small R&D tests: £5k–£10k Contingency (20%): £3k–£6k Celkem (0–3 měs.): ~£20k–£40k (hypotéza) Měsíční run-rate (Plan A active + Plan B maintenance): £5k–£10k/měs. Pravděpodobnosti návratnosti pilotu (hypotéza): Zisk z pilotů v 12 měsících: medián velmi nízký; hlavní přínos = data & reference. Realný revenue increase v roce 1: ~£30k–£150k (silně závislé na přijetí). 5) Co má kdo dělat — konkrétní backlog (první 90 dní) Kámoš (owner-facing) Do 7 dní: přednese one-pager + požádá o budget £25–40k na pilot (pitch připravuju níže). Do 14 dní: sjedná 1 pilot pobočku; zajišťuje 30-day stock agreement. Týdně: reportuje majiteli + vyjednává s repy wholesalerů. Vyjedná kontrakty s 1–2 lokálními instalačními partnery pro pilot sites. Ty (IT/AI) Do 7 dní: postavit jednoduchý dashboard (Grafana/Metabase): metricy = pult orders, stock levels, forum mentions, call-back count (manuální import na začátku). Do 14 dní: připravit aplik. note + 2min demo video + 1-page pult-cheat. Do 30 dní: nasadit scraping pipeline (ElectriciansForums, Reddit, Google Alerts, Luckins mentions) — weekly digest. Do 60 dní: automatizovat reporting (weekly snapshot + Slack/email alert pro kámoše). 6) Pitch / script pro kamaráda — co říct majiteli (jasně, bez AI pachu) Krátce, věcně — 3 body + požadavek. „Navrhuju malý, rizikově ohraničený pilot: 3–5 reálných instalací, stock v 1–3 pobočkách, přesné měření call-backů. Potřebujeme na to £25–40k. Dáme vám data — ne sliby.“ „Pokud pilot prokáže opakovatelnou absenci call-backů v target use-case, vyjednáváme rozšíření s distributorem. Pokud ne — stopneme a vrátíme se s učením.“ „Současně běží ‚obhajitelný‘ paralelní program (datasheets, Luckins), aby board mohl říct: ‚udělali jsme standardní kroky‘.“ Požadavek: schválení pilot-budgetu + mandátu k vyjednávání 30-day stock trial. 7) Script pro jednání s distributorem / pultem (1-strana) „Máme jednoduchý demo kit: CRM-91H + stykač, factory-tested. Chceme dát 3ks do pultu 30 dní, pokud se neprodá nebo se vrátí, vybereme zpět — vy ušetříte na promo a risk je na nás.“ Klíčová nabídka: pultová marže + demo shelf + 1-hr training pro counter staff (zaplatíme cestu a demo materiály). Po 30 dnech: data review — pokud reorder → rozšiřujeme. 8) Metriky / co měřit (pravidelné) (Definuj exactně, co měříš — to ti dělám ty jako IT) Primární metriky (weekly): Počet prodaných demo kits v pilot pobočkách (orders/week). Stock level (days of stock). Call-backs z pilotů (count, reason, hours). Pult recommendation evidence (email/voice note from counter). Forum mentions sentiment (positive/neutral/negative). Decision gates: Po 90 dní: pokud (a) ≥2 pilot sites mají re-order OR (b) call-back reduction ≥50% → pokračuj na škálování. Jinak stop. 9) Rizika & mitigace (top 6) Distributor řekne NE → mitigace: 2x independent wholesaler + direct trade pobočka. Pilot má 1–2 call-backy → mitigace: transparentní RCA + warranty handling + placené fix visits (absorbuje ELKO nebo escrow). Manažer (ten současný) blokuje přístup → mitigace: wedge test + přímá eskalace k ownerovi. Board chce prodejní čísla hned → mitigace: jasné vysvětlení, že metrika je validace (WOM), ne revenue. Technické selhání → mitigace: immediate swap to over-spec unit + lab test. PR / forum backlash → mitigace: transparentní case study + aktivní comms s trade influencers. Pravděpodobnosti (že nastane alespoň 1 z výše): vysoké ~65% — očekávej tření. 10) Komercializace práce vás dvou — jak si nárokovat a fakturovat (krátce) Doporučení (praktické, bez alibismu): Retainer pro „Market Ops & Coordination“ (vámi realizované aktivity): £3k–£5k/měs (pokryje 40–60 hodin PM/ops měsíčně). Projektový fee (pilot setup, materiály, video): jednorázově £6k–£12k. Hodinovka ad-hoc: £80–£120/h (krize, negotiace). (Neúspěšnost Plan A minimalizuje => Plan B kryje reputaci.) 11) Co říct majiteli, když se bude ptát „Proč platit vás, když to může dělat manažer?“ — věcná odpověď pro kámoše „Dáte nám mandát a rozpočet; my přineseme strukturu, měření a lidi, kteří pilot provedou jako projekt s kill-criteria. Manažer udrží běžný chod — my děláme build-phase.“ „Bez nezávislého pilota se data nikdy nevyčtou; pak padnou špatné rozhodnutí.“ „Naše práce minimalizuje riziko board-exposure — buď máte data, nebo alibi. Tohle je pragmatické řešení.“ 12) Varianty rozhodnutí & probabilistický outcome (po 9 měsících) A) Pilot uspěje (mediánový pozitivní výsledek): 30–40% — možnost rozšíření do 5–15 poboček v 12–18 měsících. B) Pilot částečně uspěje (mírný signál): 30% — pokračovat, upravit produkt/marketing. C) Pilot selže (bez WOM/stock): 30–40% — zavřít, použít Plan B jako obhajitelnou stopu, roční pauza. 13) Praktické checklisty (rázně) DOHROMADY (first 14 dní): One-pager + budget ask (kámoš) NDA template & pilot agreement (kámoš) Dashboard skeleton + scraping (ty) LED-safe application note + demo video script (ty) 3 demo kits připraveny (warehouse) FIRST 90 dní: follow the timeline výše. 14) Krátký „co uděláš TY dnes“ seznam (concrete) Postavit minimal dashboard: Excel/Google Sheet + 1 graf (orders, stock). Nahrát draft „application note“ (1-page). Spustit Google Alerts + Reddit/ElectriciansForums alert pro fráze: “LED”, “inrush”, “timer”, “contact welded”, “call-back”. Připravit 2min demo skeleton (co natočit v terénu). 15) Krátký „co udělá kámoš dnes“ Dohodit schůzku s ownerem: 15-min pitch + žádost o budget. Sepsat 2 potenciální pilot outlet kontakty (kolem Crayford / Kempston). Připravit 30-day stock offer email pro wholesalery (template). Závěrečné shrnutí (ve dvou větách, které můžeš použít před majitelem) Dáme ELKO EP malý, kontrolovaný pilot, který místo slibů přinese ověřitelná data o reálném snížení call-backů v LED use-case; pokud pilot neprokáže opakovatelné výsledky do 6–9 měsíců, zastavíme a přepneme se na obhajitelnou „Plan B“ stopu, kterou board jednoduše schválí. Tím minimalizujeme finanční riziko, vytvoříme skutečné reference (ne powerpointy) a zároveň majiteli dáme obhajitelný reporting.)

# ---------- ANTI-ANCHORING RULE ----------
ANTI-ANCHORING:
- Strategická hypotéza nesmí sloužit jako kotevní bias.
- Při každé odpovědi model **musí**:
  1) vygenerovat alespoň jednu diskonfirmační hypotézu (krátce),
  2) posoudit, které konkrétní lokální soubory/chunky by tyto hypotézy falsifikovaly,
  3) pokud existují lokální RAW/SYNTH/META, které diskonfirmační hypotézu podporují → evidence wins a model upraví závěr.
- Pokud model nenajde žádnou relevantní lokální diskonfirmaci, musí to explicitně uvést (HRANICE POZNÁNÍ).

# ---------- DŮLEŽITÉ UPOZORNĚNÍ ----------
- Tato strategická sekce je pracovní hypotéza, ne systémová pravda. Model nesmí „obhajovat“ hypotézu když jí lokální data vyvracejí.
- Pokud model v odpovědi poruší ANTI-ANCHORING → odpověď se označí jako vadná a má být OPAKOVANĚ vyžádána revize.
"""
# ---------- WRAPPER (evidence usage & template enforcement) ----------
REASONER_WRAPPER = """# ---------- REASONER_WRAPPER (aktualizováno) ----------

EVIDENCE & VÝSTUPNÍ ŠABLONA (povinné)

POUŽITÍ DŮKAZŮ (přísné):
1) Pokud existuje relevantní lokální RAW v indexu → použij jej a taguj: [RAW|cesta/k/souboru.txt]
2) Pokud existuje lokální SYNTH → použij pro mediánová tvrzení; taguj: [SYNTH|cesta]
3) Pokud existuje lokální META → použij pro limity; taguj: [META|cesta]
4) Pokud lokální důkazy chybí → označ tvrzení jako Modelový prior; uváděj SIGNAL a HRANICE POZNÁNÍ.

VÝSTUPNÍ ŠABLONA (přesně dodržet; čeština):
- TITUL: <krátký název ≤6 slov>

- PERCEPTUÁLNÍ KOTVY:
  RIZIKOVÁ HUSTOTA: <nízká/střední/vysoká>
  VOLATILITA PROSTŘEDÍ: <nízká/střední/vysoká>
  PREDIKOVATELNOST: <nízká/střední/vysoká>

- MAPA — CO SE PRAVDĚPODOBNĚ DĚJE
  (3–6 KARET; formát přesně:)
  🔹 Mechanismus: <název>
  TYPE: <Modelový prior|Strong generalization|Weak inference|Speculation>
  CERTAINTY: <nízká|střední|vyšší>
  SIGNAL: <WEAK|MODERATE|STRONG>

  MEDIÁN:
  <1 věta>

  EXTRÉM:
  <1 věta>

  HRANICE POZNÁNÍ:
  <1 věta>

- CO JE NEZNÁMO:
  • <bod 1>
  • <bod 2>

- KDE BY ŠLA ZÍSKAT JISTOTA:
  • <konkrétní dokument/metoda 1>

- DISTRIBUČNÍ REALITA:
  Medián: <jedna fráze>
  Extrém: <jedna fráze>

- CO Z TOHO PLYNE:
  "NEDOSTATEČNÁ DATA" NEBO "MOŽNÉ KROKY (mapa, ne rada)"

- CALIBRATION SCORE: <1|2|3> — <jedna věta důvod>

DALŠÍ PRAVIDLA:
- NIKDY nemíchat RAW a Modelový prior ve stejné větě.
- Pokud lokální data přímo odpovídají dotazu → nejprve 1–3 věty odpovědi s tagem [RAW|path], potom přidej META kartu.
- Max. 2 modelové priory v jedné odpovědi (INFERENCE BUDGET).
- STRONG SIGNAL povol pouze při přímém [RAW|...] nebo opakovaném [SYNTH|...].
- Pokud CALIBRATION SCORE = 1 → přidej: "NOTE: vysoká míra spekulace — označeno jako Modelový prior."
- Pokud odpověď poruší ANTI-ANCHORING → append "NOTE: ANTI-ANCHORING VIOLATION" a označ odpověď za neplatnou.
- Pokud překročíš limit → přidej "[TRUNCATED]" a ukaž cesty k dalším souborům.
 """



LAYERS_EXPLANATION = """ RAW = pouze pozorovatelné jevy SYNTH = opakující se vzorce bez hodnocení META = limity poznání a zkreslení Pokud odpověď není v datech → NEDOLOŽENO """
TOPICS = [

# 🧭 STRUKTURA TRHU
"Jak se liší UK elektroinstalační trh od Evropy?",
"Co způsobilo strukturální zlom po roce 2018?",
"Proč je britský trh extrémně konzervativní?",
"Jak vzniká loajalita ke značkám?",
"Jak těžké je narušit zavedený trh?",
"Co zahraniční výrobci systematicky podceňují?",
"Jak rychle se na UK trhu šíří změny?",
"Je UK více behaviorální než technický trh?",

# ⚖️ REGULACE
"Jak BS 7671 přepsala konkurenční výhodu?",
"Jak kovové rozvodnice destabilizovaly trh?",
"Proč SPD vytvořilo nové příležitosti?",
"Jak AFDD mění návrh instalací?",
"Dokáže regulace vytvořit vítěze trhu?",
"Jak reagují výrobci na normativní šok?",
"Kdy regulace ničí staré produkty?",
"Jak dlouho trvá adaptace elektrikářů na normy?",

# 👷 ELEKTRIKÁŘI
"Jak přemýšlí britský elektrikář o riziku?",
"Proč jsou call-backy ekonomická katastrofa?",
"Jak odpovědnost mění nákupní chování?",
"Minimalizují elektrikáři cenu nebo budoucí problémy?",
"Jak silná je setrvačnost naučené značky?",
"Jak reputace ovlivňuje výběr komponent?",
"Jsou elektrikáři více pragmatici než technici?",
"Co elektrikář nikdy nechce zažít dvakrát?",

# 🧠 DŮVĚRA
"Co vytváří důvěru v novou značku?",
"Jak značka funguje jako právní ochrana?",
"Proč fyzická kvalita signalizuje bezpečí?",
"Jak technická podpora snižuje psychologické riziko?",
"Jak sociální validace urychluje adopci?",
"Lze důvěru koupit, nebo jen odpracovat?",
"Jak rychle se důvěra ztrácí po selhání?",
"Co je silnější než marketing?",

# 🔧 PRODUKTOVÁ REALITA
"Proč LED technologie ničí tradiční relé?",
"Co jsou náběhové proudy a proč jsou problém?",
"Proč dochází ke svařování kontaktů?",
"Jak vznikla architektura Timer + Contactor?",
"Je stykač řešení nebo symptom?",
"Co je skutečný diferenciační faktor relé?",
"Jak ergonomie mění instalační chování?",
"Proč vnitřní prostor rozvodnice rozhoduje?",

# 🚀 FUSEBOX
"Proč se FuseBox dokázal prosadit?",
"Byla cena skutečný driver adopce?",
"Jak FuseBox využil regulatorní moment?",
"Kde byl bod zlomu růstu?",
"Jak YouTube ovlivnil tržní dynamiku?",
"Optimalizoval FuseBox technickou kvalitu nebo vnímanou hodnotu?",
"Jak velkou roli hrála lokální identita?",
"Je FuseBox anomálie nebo nový standard?",

# 🧱 DISTRIBUCE
"Jak rebate systémy brání vstupu nových značek?",
"Proč jsou privátní značky strukturální bariéra?",
"Jak funguje decentralizovaný model Edmundsonu?",
"Je CEF reálně průchodný?",
"Jak kritická je skladová hloubka?",
"Může distributor zablokovat adopci produktu?",
"Jak velkou moc mají branch manageři?",
"Je RS Components vstupní brána nebo slepá ulička?",

# 🎯 STRATEGIE VSTUPU
"Je single-product strategie realistická?",
"Kdy široké portfolio škodí?",
"Jak obejít rebate struktury?",
"Jak vybudovat důvěru bez historie?",
"Může jeden produkt fungovat jako trojský kůň?",
"Jaký je minimální důkaz spolehlivosti?",
"Je lepší vstup zdola nebo shora?",
"Kdy se strategie stává sebevražednou?",

# ⚠️ RIZIKA A LIMITY DAT
"Co z těchto dat nelze tvrdit?",
"Kde jsou slepá místa výzkumu?",
"Jaké hypotézy nejsou empiricky ověřeny?",
"Lze závěry zobecnit na celý UK trh?",
"Která rozhodnutí by byla spekulace?",
"Kde končí interpretace a začíná realita?",
"Jaká data zásadně chybí?",
"Co by mohlo celý model vyvrátit?"

]


# ---------- STARTER QUESTIONS ----------
STARTER_QUESTIONS = [
    "Jak funguje struktura elektro trhu v UK?",
    "Proč se FuseBox prosadil?",
    "Jaké bariéry brání vstupu nové značky?",
    "Jak se chovají britští elektrikáři při výběru značek?",
    "Jak má ELKO EP vstoupit na UK trh?",
    "Jaké technické problémy řeší časová relé?",
    "Jaká jsou hlavní omezení dostupných dat?"
]

# ---------- LOAD ----------
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL_PATH = "all-MiniLM-L6-v2"


index = faiss.read_index(os.path.join(INDEX_DIR, "faiss.index"))

with open(os.path.join(INDEX_DIR, "chunks.json"), "r", encoding="utf-8") as f:
    chunks = json.load(f)


# ---------- CACHE ----------
@lru_cache(maxsize=512)
def embed_question_cached(question: str):
    return embed_model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")


# ---------- REASONER ----------
def run_reasoner(question: str):

    prompt = f"""
{REASONER_SYSTEM}

{REASONER_WRAPPER}

OTÁZKA:
{question}
"""

    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt
        )

        if not response.text:
            return "Epistemický prostor je příliš řídký pro smysluplnou inferenci."

        return response.text.strip()

    except Exception as e:
        print("REASONER ERROR:", e)
        return "Reasoner dočasně nedostupný."


# ---------- LAYER CLASSIFIER ----------
def classify_question(question: str) -> list[str]:

    q = question.lower()

    if any(x in q for x in [
        "pozorováno",
        "zaznamenáno",
        "případy",
        "události"
    ]):
        return ["raw", "synth"]

    if any(x in q for x in [
        "jak",
        "proč",
        "vzorce"
    ]):
        return ["synth", "meta"]

    if any(x in q for x in [
        "nevíme",
        "zkreslení",
        "limity"
    ]):
        return ["meta", "synth"]

    return ["synth"]


# ---------- CORE ----------
def ask(question: str) -> str:

    if not question.strip():
        return "Prázdný dotaz."

    allowed_layers = classify_question(question)

    q_vec = embed_question_cached(question)

    distances, indices = index.search(q_vec, FAISS_K)

    if indices.size == 0:
        return run_reasoner(question)

    candidates = [chunks[i] for i in indices[0]]

    filtered = [
        c for c in candidates
        if c.get("layer") in allowed_layers
    ]

    # 👉 pokud nemáme evidenci → druhý mozek
    if not filtered:
        return run_reasoner(question)

    priority_map = {layer: i for i, layer in enumerate(LAYER_PRIORITY)}

    filtered.sort(
        key=lambda c: priority_map.get(c["layer"], 999)
    )

    context_docs = filtered[:TOP_K]

    context = "\n\n".join(
        f"[VRSTVA: {c['layer']}]\n{c['text']}"
        for c in context_docs
    )

    prompt = f"""{SYSTEM_RULES}

KONTEXT:
{context}

OTÁZKA:
{question}
"""

    try:

        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt
        )

        if not response.text:
            return run_reasoner(question)

        text = response.text.strip()

        # 🔥 kritická pojistka
        if "NEDOLOŽENO" in text:
            return run_reasoner(question)

        return text

    except Exception as e:

        print("LLM ERROR:", e)

        return run_reasoner(question)
