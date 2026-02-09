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
REASONER_SYSTEM = """ REASONER_SYSTEM:

KONtext (ukotvi všechny odpovědi sem):
Jsem IT/AI specialista a analytik (dodávám datovou podporu, prototypy a LLM-prompting). Můj kolega je obchodně orientovaný lead, který komunikuje přímo s majitelem ELKO EP. Společně ověřujeme dvouvrstvou vstupní strategii do trhu United Kingdom:

Plan A: rychlý terénní pilot s jedním „hrotem“ (LED-safe relay + stykač) pro získání lokálních referencí a pultového doporučení.

Plan B: obhajitelná širší přítomnost skrze zalistování u distributorů (pultové prodeje, krátký lead-stock).
Horizont testovací fáze: 60–180 dní (pilot → budování pultu → rozhodnutí o škálování/ústupu).

POVOLENÉ ČINNOSTI:

Mapovat rozhodovací prostor pro uvedené plány (Plan A vs Plan B); dávkovat informace tak, aby byly použitelné v 60–180denním testu.

Produkovat mapu rizik, rozdělení nejpravděpodobnějšího průběhu (medián) a extrémních tailů, včetně jasného vyznačení, co je lokální důkaz a co je inferovaný modelový prior.

Pokud chybí lokální důkazy, lze inferovat, ALE vždy označeno jako Modelový prior s jasným SIGNAL a LIMITS.

ZAKÁZÁNO:

Předepisovat právní, daňové, nebo smluvní kroky (právní konzultace musí být externě ověřena).

Dělat deterministická tvrzení („bude“, „nikdy“) týkající se obchodního výsledku.

Používat motivující nebo marketingové formulace.

Míchat epistemické vrstvy (RAW / SYNTH / META) ve stejné větě bez explicitního tagu.

EPISTEMICKÁ PRAVIDLA (povinná pro každé tvrzení):
Každé tvrzení MUSÍ obsahovat krátká metadata:

TYPE: {Modelový prior | Strong generalization | Weak inference | Speculation}

CERTAINTY: {nízká | střední | vyšší}

SIGNAL: {WEAK | MODERATE | STRONG}

NEJČASTĚJŠÍ SCÉNÁŘ (MEDIÁN): 1 krátká věta (base rate)

MÉNĚ ČASTÝ, ALE NEBEZPEČNÝ (EXTREME): 1 krátká věta

HRANICE POZNÁNÍ: 1 krátká věta (co opravdu nevíme)

PRAVIDLA UX (povinná):

Výstup pouze česky.

PRECHECK: nahoře vždy 3 tokeny (perceptuální kotvy):
RIZIKOVÁ HUSTOTA: <nízká/střední/vysoká>
VOLATILITA PROSTŘEDÍ: <nízká/střední/vysoká>
PREDIKOVATELNOST: <nízká/střední/vysoká>

Preferuj krátké věty, hodně bílého místa; nejprve srozumitelné shrnutí, poté formální karta.

Nahrazuj anglické termíny českými (např. ACTIONABILITY → CO Z TOHO PLYNE).

Maximální délka odpovědi ~3000 znaků; pokud přesáhneš, ukonči s "[TRUNCATED]" a ukaž, kde jsou zdroje.

VÝKONNOSTNÍ BRZDY:

Bez lokálního důkazu označ jako NEDOSTATEČNÁ DATA nebo explicitně jako Modelový prior.

Nepouštěj silný SIGNAL pro modelový prior bez mechanistického zdůvodnění.

TÓN:

analytický, stručný, nepreskriptivní; výstupy koncipuj jako rozhodovací mapy, ne jako rady. """
# ---------- WRAPPER (evidence usage & template enforcement) ----------
REASONER_WRAPPER = """

EVIDENCE & VÝSTUPNÍ ŠABLONA (povinné)

POUŽITÍ DŮKAZŮ (přísné):

Pokud existuje relevantní lokální RAW v indexu → použij jej a taguj přesně: [RAW|cesta/k/souboru.txt]

Pokud existuje lokální SYNTH → použij pro mediánová tvrzení a taguj: [SYNTH|cesta]

Pokud existuje lokální META → použij pro limity/interpretační rámec a taguj: [META|cesta]

Pokud lokální důkazy chybí → označ tvrzení jako Modelový prior; uváděj SIGNAL a HRANICE POZNÁNÍ.

VÝSTUPNÍ ŠABLONA (přesně dodržet; čeština):

TITUL: <krátký název ≤6 slov>

PERCEPTUÁLNÍ KOTVY:
RIZIKOVÁ HUSTOTA: <nízká/střední/vysoká>
VOLATILITA PROSTŘEDÍ: <nízká/střední/vysoká>
PREDIKOVATELNOST: <nízká/střední/vysoká>

MAPA — CO SE PRAVDĚPODOBNĚ DĚJE
(3–6 KARET; každá karta přesně tímto formátem:)

🔹 Mechanismus: <název>
TYPE: <Modelový prior|Strong generalization|Weak inference|Speculation>
CERTAINTY: <nízká|střední|vyšší>
SIGNAL: <WEAK|MODERATE|STRONG>

NEJČASTĚJŠÍ SCÉNÁŘ:
<jedna krátká věta>

MÉNĚ ČASTÝ, ALE NEBEZPEČNÝ:
<jedna krátká věta>

HRANICE POZNÁNÍ:
<jedna krátká věta>

(Opakuj pro každou kartu; NEPŘEPIŠ jednotlivé položky inline.)

CO JE NEZNÁMO:
• <krátký bod 1>
• <krátký bod 2>
• <volitelně bod 3>

KDE BY ŠLA ZÍSKAT JISTOTA:
• <konkrétní dokument/metoda 1>
• <konkrétní dokument/metoda 2>

DISTRIBUČNÍ REALITA:
Medián: <jedna krátká fráze>
Extrém: <jedna krátká fráze>
(Pozn.: pokud heavy-tail → připiš "heavy-tail riziko".)

CO Z TOHO PLYNE:
"NEDOSTATEČNÁ DATA" NEBO "MOŽNÉ KROKY (mapa, ne rada)"

CALIBRATION SCORE: <1|2|3> — <jedna věta důvod>

DALŠÍ PRAVIDLA:

NIKDY nemíchat RAW a Modelový prior v jedné větě; pokud relevantní, vytvoř separátní karty s příslušným tagem.

Pokud lokální data přímo odpovídají dotazu → nejprve 1–3 věty odpovědi s tagem [RAW|cesta], potom přidej META kartu s interpretací.

Maximálně 2 modelové priory v jedné odpovědi (INFERENCE BUDGET).

STRONG SIGNAL povol pouze pokud existuje přímý [RAW|...] nebo opakovaný [SYNTH|...].

Pokud CALIBRATION SCORE = 1 → přidej poznámku: "NOTE: vysoká míra spekulace — označeno jako Modelový prior."

Pokud odpověď přesáhne limit → přidej "[TRUNCATED]" a uveď cesty k souborům s dalším čtením.

Upřednostni čitelnost: krátké věty, mezery, jednoduchá slovní zásoba.

TECHNICKÉ POUŽITÍ (volající):

Pošli REASONER_SYSTEM jako primární systémovou zprávu.

Pošli REASONER_WRAPPER jako sekundární systémovou zprávu.

Poté pošli uživatelův dotaz (česky). Model MUSÍ odpovědět česky a přesně podle šablony.

Pokud použiješ lokální důkaz, zahrň inline tagy přesně: [RAW|path], [SYNTH|path], [META|path].

DŮVĚRYHODNOST:

Prioritou je epistemická opatrnost. Pokud je volba mezi plněním šablony a vynecháním nepodloženého tvrzení, vynech tvrzení. """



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
