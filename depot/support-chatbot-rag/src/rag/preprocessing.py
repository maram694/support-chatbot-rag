"""Préparation du corpus : récupération, manifeste, nettoyage, sélection, découpage en chunks.

Étapes (chacune est une fonction, `main()` les enchaîne) :
  1. recuperer_corpus()          clone la documentation Hugging Face à un commit figé
  2. creer_manifeste()           un fichier = une ligne (titre, catégorie, URL de citation)
  3. copier_documents_bruts()    copie les pages dans data/raw
  4. nettoyer_corpus()           nettoyage Markdown/HTML (le code est mis à l'abri)
  5. selectionner_documents()    écarte les pages destinées aux contributeurs
  6. decouper_corpus()           chunks par section, titres conservés
  7. decouper_tables()           découpe des très grands tableaux

Lancer :  python -m src.rag.preprocessing
"""
import hashlib
import html
import json
import re
import shutil
import subprocess
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import ftfy
import pandas as pd

from src.rag.config import (
    CHEMIN_CHUNKS, CHEMIN_CHUNKS_TABLES, CHEMIN_CLEAN, CHEMIN_MANIFEST, CHEMIN_SELECTION,
    COMMIT, DOCS_DIR, EXTENSIONS_DOCS, RAW_DIR, REPO_DIR, REPO_URL, TAILLE_MAX_MOTS, URL_DOCS,
    creer_dossiers, enregistrer_config, lire_jsonl,
)

TAILLE_MAX = TAILLE_MAX_MOTS   # nom utilisé par decouper_tableau


# ======================================================================
# 1-3. RÉCUPÉRATION DU CORPUS
# ======================================================================
def recuperer_corpus():
    """Clone la doc à une version figée (commit) et renvoie (liste des fichiers, commit)."""
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)

    if not REPO_DIR.exists():
        subprocess.run(
            [
                "git", "clone", "--depth", "1",
                "--filter=blob:none", "--sparse",
                REPO_URL,
                str(REPO_DIR),
            ],
            check=True,
        )

    subprocess.run(
        ["git", "-C", str(REPO_DIR), "sparse-checkout", "set", "docs/source/en"],
        check=True,
    )

    # version figée du corpus (sinon on prend la dernière version, qui change)
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", COMMIT], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", COMMIT], check=True)

    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Dossier introuvable : {DOCS_DIR}")

    fichiers = [
        chemin for chemin in DOCS_DIR.rglob("*")
        if chemin.is_file() and chemin.suffix.lower() in EXTENSIONS_DOCS
    ]

    commit = subprocess.check_output(
        ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    if commit != COMMIT:
        raise RuntimeError(f"Mauvais commit : {commit}")

    enregistrer_config("corpus_commit", commit)
    return fichiers, commit


def creer_manifeste(fichiers, commit):
    """Décrit chaque document avant nettoyage : id, chemin, titre, catégorie, URL de citation."""
    lignes = []

    for chemin in sorted(fichiers):
        texte = chemin.read_text(encoding="utf-8", errors="replace")

        if not texte.strip():
            continue

        relatif = chemin.relative_to(DOCS_DIR)
        chemin_relatif = relatif.as_posix()

        titre = None
        for ligne in texte.splitlines():
            resultat = re.match(r"^\s{0,3}#\s+(.+?)\s*#*\s*$", ligne)
            if resultat:
                titre = resultat.group(1).strip()
                break

        if not titre:
            titre = chemin.stem.replace("_", " ").replace("-", " ").title()

        parties = relatif.parts
        categorie = parties[0] if len(parties) > 1 else "general"

        route = relatif.with_suffix("").as_posix()
        if route == "index":
            route = ""
        elif route.endswith("/index"):
            route = route[:-len("/index")]

        url_doc = URL_DOCS
        if route:
            url_doc += "/" + route

        url_github = (
            f"https://github.com/huggingface/transformers/blob/"
            f"{commit}/docs/source/en/{chemin_relatif}"
        )

        lignes.append({
            "doc_id": chemin_relatif,
            "fichier": chemin_relatif,
            "titre": titre,
            "categorie": categorie,
            "url": url_doc,
            "source_github": url_github,
            "nb_mots": len(re.findall(r"\w+", texte, flags=re.UNICODE)),
        })

    manifest = pd.DataFrame(lignes)
    CHEMIN_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(CHEMIN_MANIFEST, index=False, encoding="utf-8")
    return manifest


def copier_documents_bruts(manifest, commit):
    """Copie les pages dans data/raw (16 copies en parallèle). Renvoie le dossier des documents bruts."""
    raw_docs = RAW_DIR / f"transformers_docs_{commit[:12]}"
    raw_docs.mkdir(parents=True, exist_ok=True)

    def copier(rel):
        source = DOCS_DIR / rel
        destination = raw_docs / rel

        # ignorer les pages déjà copiées (une relance devient presque instantanée)
        if destination.exists() and destination.stat().st_size == source.stat().st_size:
            return

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(copier, manifest["fichier"]))

    absents = [rel for rel in manifest["fichier"] if not (raw_docs / rel).exists()]
    if absents:
        print("Pages absentes :", len(absents))
    return raw_docs


def inventaire_perimetre(manifest):
    """Repère les pages destinées aux contributeurs (inventaire seulement : rien n'est supprimé)."""
    motifs = r"contribut|add_new_model|add_new_pipeline|internal|how_to_hack"
    return manifest[
        manifest["fichier"].str.contains(motifs, case=False, regex=True, na=False)
        | manifest["titre"].str.contains(motifs, case=False, regex=True, na=False)
    ]


# ======================================================================
# 4. NETTOYAGE (code du notebook, inchangé)
# ======================================================================
# Compteur d'anomalies rencontrées pendant le nettoyage (affiché à la fin)
ALERTES = Counter()

# --- Caractères -------------------------------------------------------------
# On garde \u200c / \u200d (ZWNJ / ZWJ) : utiles pour certaines langues et les emojis composés
INVISIBLES = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
ESPACES_EXOTIQUES = re.compile(r"[\xa0\u1680\u2000-\u200a\u202f\u205f\u3000]")
CONTROLES = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]")

# --- Code (protégé pendant tout le nettoyage) -------------------------------
OUVERTURE_FENCE = re.compile(r"^[ \t]*(?:>[ \t]?)*(`{3,}|~{3,})")
CODE_EN_LIGNE = re.compile(r"(?<!`)(`+)(?!`)([^\n]+?)(?<!`)\1(?!`)")


CALLOUT_OUVERTURE = re.compile(r"^[ \t]*>[ \t]*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*(.*)$", re.I)
def convertir_callouts(texte):
    lignes=texte.split("\n"); sortie=[]; i=0; cloture=None
    while i < len(lignes):
        ligne=lignes[i]
        if cloture:
            sortie.append(ligne)
            if cloture.match(ligne): cloture=None
            i+=1; continue
        m=OUVERTURE_FENCE.match(ligne)
        if m:
            q=m.group(1); cloture=re.compile(r"^[ \t]*"+re.escape(q[0])+"{"+str(len(q))+r",}[ \t]*$")
            sortie.append(ligne); i+=1; continue
        c=CALLOUT_OUVERTURE.match(ligne)
        if not c: sortie.append(ligne); i+=1; continue
        corps=[c.group(2)] if c.group(2).strip() else []; i+=1
        while i<len(lignes) and re.match(r"^[ \t]*>",lignes[i]):
            corps.append(re.sub(r"^[ \t]*>[ \t]?","",lignes[i])); i+=1
        e=c.group(1).capitalize(); t="\n".join(corps).strip()
        sortie+=["", f"{e}: {t}" if t else f"{e}:", ""]
    return "\n".join(sortie)


LISTE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]")


def proteger_code_indente(texte, stock):
    """Protège un bloc indenté (4 espaces) seulement s'il suit un paragraphe ordinaire :
    les suites de listes, le contenu HTML et [[autodoc]] restent traités normalement."""
    lignes, sortie, i = texte.split("\n"), [], 0
    precedente = ""
    while i < len(lignes):
        ligne = lignes[i]
        debut = (ligne.startswith("    ") and ligne.strip() and i > 0 and not lignes[i-1].strip()
                 and precedente and not precedente[0].isspace() and precedente[0] not in "<[|\x00"
                 and not LISTE.match(precedente) and not LISTE.match(ligne))
        if not debut:
            sortie.append(ligne)
            if ligne.strip():
                precedente = ligne
            i += 1
            continue
        j = i
        while j < len(lignes) and (lignes[j].startswith("    ") or not lignes[j].strip()):
            j += 1
        while not lignes[j-1].strip():
            j -= 1
        stock.append("\n".join(lignes[i:j]))
        sortie.append(f"\x00{len(stock)-1}\x00")
        i = j
    return "\n".join(sortie)


def proteger_blocs_code(texte, stock):
    """Remplace chaque bloc ``` ou ~~~ par un repère. Un bloc jamais fermé est
    protégé jusqu'à la fin du fichier (et signalé) au lieu d'être nettoyé."""
    lignes = texte.split("\n")
    sortie = []
    i = 0
    while i < len(lignes):
        m = OUVERTURE_FENCE.match(lignes[i])
        if not m:
            sortie.append(lignes[i])
            i += 1
            continue
        marqueur = m.group(1)
        fermeture = re.compile(
            r"^[ \t]*(?:>[ \t]?)*" + re.escape(marqueur[0]) + "{" + str(len(marqueur)) + r",}[ \t]*$"
        )
        j = i + 1
        while j < len(lignes) and not fermeture.match(lignes[j]):
            j += 1
        if j >= len(lignes):
            ALERTES["bloc_code_non_ferme"] += 1
            bloc, i = lignes[i:], len(lignes)
        else:
            bloc, i = lignes[i:j + 1], j + 1
        stock.append("\n".join(bloc))
        sortie.append(f"\x00{len(stock) - 1}\x00")
    return "\n".join(sortie)


# --- Balises HTML -----------------------------------------------------------
# Balises de mise en page : on retire la balise, on garde le contenu.
# Les balises qui sont du vrai texte (<think>, <mask>, <unk>, <pad>, <s>, </s>) ne sont PAS ici.
BALISES_LAYOUT = (
    r"Tip|hfoption|hfoptions|frameworkcontent|pt|tf|jax|flax|div|details|summary|p|span|small|center|br|a|"
    r"h[1-6]|figure|figcaption|picture|table|thead|tbody|tfoot|caption|colgroup|col|tr|td|th|"
    r"code|b|i|u|em|strong|sup|sub|kbd|abbr|cite|big|tt|font|wbr|hr|pre|"
    r"ul|ol|li|dl|dt|dd|blockquote|section|article|header|footer|nav|main|aside|"
    r"video|audio|progress"
)
BALISES_VIDES = r"iframe|PipelineTag|Youtube|EditOnGithub|video|audio|source|progress|embed"

# Bruit pour les descriptions d'images (badges, schémas décoratifs)
BRUIT_ALT = {"", "drawing", "sdpa", "flashattention", "pytorch", "tensor parallelism"}

# Cible d'un lien Markdown : accepte UN niveau de parenthèses (ex. .../Foo_(bar))
_CIBLE = r"(?:[^()\s]|\([^()\s]*\))+"
_TITRE = r"(?:\s+(?:\"[^\"]*\"|'[^']*'))?"
IMAGE_MD = re.compile(r"!\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*" + _CIBLE + _TITRE + r"\s*\)")
LIEN_EXTERNE = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*(https?://" + _CIBLE + r")" + _TITRE + r"\s*\)")
LIEN_RELATIF = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*(?!https?://)" + _CIBLE + _TITRE + r"\s*\)")

# Entités HTML : seulement celles qui se terminent par ';'.
# html.unescape seul transforme aussi "&section=2" en "§ion=2" et "&region=" en "®ion=" dans les URL.
ENTITE = re.compile(r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")


# --- Ajouts -----------------------------------------------------------------
GARDER_URLS = False   # True : garder "libellé (https://...)" dans le texte
MIN_MOTS = 50         # en dessous : document signalé (pas supprimé)

FRONTMATTER = re.compile(r"\A---\n(?=[\w-]+:).*?\n---[ \t]*\n", re.S)
# [`~Classe.methode`] -> `methode` ; [`Classe`] -> `Classe` (les vrais liens sont exclus)
REF = re.compile(r"\[`(~?)([^`\n]+)`\](?![(\[])")
DATES_MODELE = re.compile(
    r"(?m)^[ \t]*\*This (?:model|class) was (?:released|published|contributed|added)\b[^\n]*\*[ \t]*$"
)


def _simplifier_ref(m):
    nom = m.group(2)
    if m.group(1):
        nom = nom.split(".")[-1]
    return f"`{nom}`"


def _alt_image(m):
    if "shields.io" in m.group(0).lower():
        return ""
    alt = re.search(
        r'\balt\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))', m.group(0), flags=re.I
    )
    valeur = next((g for g in alt.groups() if g is not None), "").strip() if alt else ""
    valeur = " ".join(valeur.split())
    return "" if valeur.lower() in BRUIT_ALT else f" Image : {valeur} "


def _alt_markdown(m):
    if "shields.io" in m.group(0).lower():
        return ""
    valeur = " ".join(m.group(1).split())
    return "" if valeur.lower() in BRUIT_ALT else f" {valeur} "


def _lien_html(m):
    url = (m.group(1) or m.group(2) or "").strip()
    libelle = " ".join(re.sub(r"<[^>]+>", "", m.group(3)).split())
    if not libelle:
        return ""
    if GARDER_URLS and url.lower().startswith(("http://", "https://")) and libelle != url:
        return f"{libelle} ({url})"
    return libelle


def _titre_html(m):
    contenu = " ".join(re.sub(r"<[^>]+>", "", m.group(2)).split())
    return f"\n\n{'#' * int(m.group(1))} {contenu}\n\n" if contenu else ""


def normaliser_caracteres(texte):
    texte = ESPACES_EXOTIQUES.sub(" ", texte)
    texte = INVISIBLES.sub("", texte)
    texte = CONTROLES.sub("", texte)
    return unicodedata.normalize("NFC", texte)


def nettoyer_texte(texte):
    # 0) fins de ligne uniformes ; le caractère NUL sert de repère, il ne doit pas venir du fichier
    texte = texte.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if "\ufffd" in texte:
        ALERTES["caractere_remplacement_U+FFFD"] += 1

    texte = FRONTMATTER.sub("", texte)
    texte = convertir_callouts(texte)

    # 1) mettre le code à l'abri
    stock = []

    def proteger(m):
        stock.append(m.group(0))
        return f"\x00{len(stock) - 1}\x00"

    texte = proteger_blocs_code(texte, stock)
    texte = proteger_code_indente(texte, stock)
    texte = ftfy.fix_encoding(texte)          # mojibake, hors blocs de code
    texte = REF.sub(_simplifier_ref, texte)   # références doc-builder
    texte = DATES_MODELE.sub("", texte)       # dates conservées en métadonnées
    texte = CODE_EN_LIGNE.sub(proteger, texte)

    # 2) commentaires, <script>, <style> (avec leur contenu)
    texte = re.sub(r"<!--.*?-->", "", texte, flags=re.S)
    texte = re.sub(r"<(script|style)\b[^>]*>.*?</\1\s*>", "", texte, flags=re.I | re.S)

    # 3) images HTML : garder la description utile
    texte = re.sub(r"<literalinclude>.*?</literalinclude>", "", texte, flags=re.I | re.S)
    texte = re.sub(r"<img\b[^>]*>", _alt_image, texte, flags=re.I)

    # 4) balises sans texte utile
    texte = re.sub(
        rf"<(?:{BALISES_VIDES})\b[^>]*?/?>(?:\s*</(?:iframe|progress|video|audio)\s*>)?",
        "", texte, flags=re.I | re.S,
    )

    # 5) tableaux HTML : une rangée par ligne, cellules séparées par " | "
    texte = re.sub(r"</t[dh]>\s*<t[dh]\b[^>]*>", " | ", texte, flags=re.I)
    texte = re.sub(r"</tr\s*>\s*", "\n", texte, flags=re.I)

    # 6) structure : sauts de ligne, listes, titres HTML, liens HTML
    texte = re.sub(r"<br\s*/?>", "\n", texte, flags=re.I)
    texte = re.sub(r"<li\b[^>]*>", "\n- ", texte, flags=re.I)
    texte = re.sub(r"<h([1-6])\b[^>]*>(.*?)</h\1\s*>", _titre_html, texte, flags=re.I | re.S)
    texte = re.sub(r"</(?:p|ul|ol|dt|dd|summary|figcaption|blockquote)\s*>", "\n", texte, flags=re.I)
    texte = re.sub(
        r"<a\b[^>]*?\bhref\s*=\s*(?:\"([^\"]*)\"|'([^']*)')[^>]*>(.*?)</a\s*>",
        _lien_html, texte, flags=re.I | re.S,
    )
    texte = re.sub(r"<(https?://[^>\s]+)>", r"\1", texte)  # <https://...> -> https://...

    # 7) conserver l'information portée par les balises avant de les retirer
    texte = re.sub(r"<hfoption\b[^>]*\bid\s*=\s*\"([^\"]*)\"[^>]*>", r"\n\n\1 :\n\n", texte, flags=re.I)
    texte = re.sub(r"<pt>", "\n\nPyTorch :\n\n", texte, flags=re.I)
    texte = re.sub(r"<tf>", "\n\nTensorFlow :\n\n", texte, flags=re.I)
    texte = re.sub(r"<jax>", "\n\nJAX :\n\n", texte, flags=re.I)
    texte = re.sub(r"<flax>", "\n\nFlax :\n\n", texte, flags=re.I)
    texte = re.sub(r"<Tip\b[^>]*\bwarning\s*=\s*\{?\s*true[^>]*>\s*", "\n\nWarning: ", texte, flags=re.I)
    texte = re.sub(r"<Tip\b[^>]*>\s*", "\n\nTip: ", texte, flags=re.I)

    # 8) retirer les balises de mise en page restantes (le contenu reste)
    texte = re.sub(rf"</?(?:{BALISES_LAYOUT})(?=[\s/>])[^>]*>", "", texte, flags=re.I)

    # 9) syntaxe doc-builder et Markdown
    texte = re.sub(r"(?m)^[ \t]*\[\[autodoc\]\].*(?:\n[ \t]+-.*)*", "", texte)   # AVANT les autres ancres
    texte = re.sub(r"\[\[[\w.:-]+\]\]", "", texte)                               # [[open-in-colab]]
    texte = re.sub(r"(?m)[ \t]*\{#[\w.:-]+\}[ \t]*$", "", texte)                 # ## Titre {#ancre}
    texte = IMAGE_MD.sub(_alt_markdown, texte)
    texte = LIEN_EXTERNE.sub(r"\1 (\2)" if GARDER_URLS else r"\1", texte)
    texte = LIEN_RELATIF.sub(r"\1", texte)

    # 10) entités HTML (&amp; &lt; &nbsp; &#8203; ...) APRÈS les balises :
    #     un "&lt;unk&gt;" écrit dans la doc doit rester du texte
    texte = ENTITE.sub(lambda m: html.unescape(m.group(0)), texte)

    # 11) espaces et lignes vides
    texte = re.sub(r"(?m)^ {0,3}(#{1,6}[ \t]+\S.*)$", r"\n\1\n", texte)   # titre = bloc isolé (utile au découpage)
    texte = ESPACES_EXOTIQUES.sub(" ", texte)
    texte = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", texte)                 # les indentations en début de ligne restent
    texte = re.sub(r"[ \t]+\n", "\n", texte)
    texte = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", texte)

    # 12) remettre le code intact, puis normaliser les caractères (NFC, invisibles, espaces insécables)
    texte = normaliser_caracteres(texte)
    texte = re.sub(r"\x00(\d+)\x00", lambda m: stock[int(m.group(1))], texte)
    return texte.strip()


def safe_str(val):
    return "" if pd.isna(val) else str(val).strip()


def nettoyer_corpus(manifest, raw_docs):
    """Nettoie chaque page, écarte vides/doublons, écrit data/processed/docs_clean.jsonl."""
    documents_nettoyes = []
    doublons = []
    empreintes = set()
    fichiers_vides = []
    fichiers_manquants = []
    documents_courts = []

    for _, ligne in manifest.iterrows():
        chemin = raw_docs / ligne["fichier"]

        if not chemin.exists():
            fichiers_manquants.append(ligne["fichier"])
            continue

        texte_brut = chemin.read_text(encoding="utf-8", errors="replace")
        texte_propre = nettoyer_texte(texte_brut)

        if not texte_propre:
            fichiers_vides.append(ligne["fichier"])
            continue

        if len(texte_propre.split()) < MIN_MOTS:
            documents_courts.append(ligne["fichier"])

        empreinte = hashlib.sha256(texte_propre.encode("utf-8")).hexdigest()
        if empreinte in empreintes:
            doublons.append(ligne["fichier"])
            continue
        empreintes.add(empreinte)

        documents_nettoyes.append({
            "doc_id": safe_str(ligne.get("doc_id", ligne["fichier"])),
            "titre": safe_str(ligne["titre"]),
            "categorie": safe_str(ligne.get("categorie", "")),
            "url": safe_str(ligne["url"]),
            "citation_url": safe_str(ligne.get("source_github")) or safe_str(ligne["url"]),
            "texte": texte_propre,
            "infos_modele": [d.strip(" \t*") for d in DATES_MODELE.findall(texte_brut)],
        })

    CHEMIN_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    with CHEMIN_CLEAN.open("w", encoding="utf-8") as fichier:
        for document in documents_nettoyes:
            fichier.write(json.dumps(document, ensure_ascii=False) + "\n")

    bilan = {
        "documents nettoyés": len(documents_nettoyes),
        "documents vides": len(fichiers_vides),
        "fichiers manquants": len(fichiers_manquants),
        "doublons exacts écartés": len(doublons),
        "alertes": dict(ALERTES),
        "documents courts à vérifier": len(documents_courts),
    }
    return documents_nettoyes, bilan


# ======================================================================
# 5-6. SÉLECTION DES DOCUMENTS À INDEXER
# ======================================================================
def selectionner_documents(manifest):
    """Garde la doc destinée aux utilisateurs ; écarte les pages internes et de contribution."""
    masque_exclusion = (
        manifest["fichier"].str.match(r"^internal/", case=False, na=False)
        | manifest["fichier"].str.match(
            r"^(add_new_model|add_new_pipeline|contributing)\.md$",
            case=False,
            na=False,
        )
        | manifest["fichier"].str.match(
            r"^quantization/contribute\.md$",
            case=False,
            na=False,
        )
    )
    ids_exclus = set(manifest.loc[masque_exclusion, "doc_id"])

    documents = lire_jsonl(CHEMIN_CLEAN)
    selectionnes = [doc for doc in documents if doc["doc_id"] not in ids_exclus]

    with CHEMIN_SELECTION.open("w", encoding="utf-8") as fichier:
        for doc in selectionnes:
            fichier.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return selectionnes


# ======================================================================
# 7. DÉCOUPAGE EN CHUNKS (code du notebook, inchangé)
# ======================================================================
def extraire_blocs_markdown(texte):
    lignes = texte.splitlines()
    blocs = []
    paragraphe = []
    clotures_manquantes = 0
    i = 0

    def ajouter_paragraphe():
        contenu = "\n".join(paragraphe).strip()
        if contenu:
            blocs.append(("texte", contenu))
        paragraphe.clear()

    while i < len(lignes):
        ligne = lignes[i]
        ouverture = re.match(r"^[ \t]*(`{3,}|~{3,})", ligne)

        if ouverture:
            ajouter_paragraphe()
            marqueur = ouverture.group(1)
            caractere = marqueur[0]
            longueur = len(marqueur)
            bloc_code = [ligne]
            i += 1

            while i < len(lignes):
                bloc_code.append(lignes[i])
                fermeture = re.match(
                    r"^[ \t]*" + re.escape(caractere)
                    + r"{" + str(longueur) + r",}[ \t]*$",
                    lignes[i],
                )
                i += 1
                if fermeture:
                    break
            else:
                clotures_manquantes += 1

            blocs.append(("code", "\n".join(bloc_code).strip()))
            continue

        if not ligne.strip():
            ajouter_paragraphe()
        else:
            paragraphe.append(ligne)

        i += 1

    ajouter_paragraphe()
    return blocs, clotures_manquantes


def decouper_paragraphe(texte, taille_max=TAILLE_MAX_MOTS):
    # CORRIGÉ : on garde le séparateur d'origine (espace OU saut de ligne),
    # sinon les listes "- a.\n- b." deviennent "- a. - b." sur une seule ligne
    morceaux_et_seps = re.split(r"((?<=[.!?])\s+)", texte.strip())
    phrases = morceaux_et_seps[0::2]
    separateurs = morceaux_et_seps[1::2]
    morceaux = []
    courant = ""
    sep_precedent = ""

    for k, phrase in enumerate(phrases):
        if phrase:
            proposition = f"{courant}{sep_precedent}{phrase}" if courant else phrase
            if courant and len(proposition.split()) > taille_max:
                morceaux.append(courant)
                courant = phrase
            else:
                courant = proposition
        sep_precedent = separateurs[k] if k < len(separateurs) else ""

    if courant:
        morceaux.append(courant)

    return morceaux


def decouper_document(texte, taille_max=TAILLE_MAX_MOTS):
    blocs, clotures_manquantes = extraire_blocs_markdown(texte)
    chunks = []
    titres = []
    courant = []
    mots_courants = 0

    def enregistrer_chunk():
        nonlocal courant, mots_courants

        if courant:
            contenu = "\n\n".join(courant).strip()
            contexte = "\n".join(titres)
            chunk_texte = f"{contexte}\n\n{contenu}" if contexte else contenu
            chunks.append(chunk_texte.strip())
            courant = []
            mots_courants = 0

    for type_bloc, bloc in blocs:
        correspondance = re.fullmatch(r"(#{1,6})\s+(.+?)\s*#*", bloc)

        if type_bloc == "texte" and correspondance:
            enregistrer_chunk()  # CORRIGÉ : un nouveau titre ferme le chunk précédent
            niveau = len(correspondance.group(1))
            titres = titres[:niveau - 1] + [bloc]
            continue

        morceaux = (
            [bloc]
            if type_bloc == "code"
            else decouper_paragraphe(bloc, taille_max)
        )

        for morceau in morceaux:
            nb_mots = len(morceau.split())

            if courant and mots_courants + nb_mots > taille_max:
                enregistrer_chunk()

            # Les blocs de code restent entiers, même s'ils dépassent la cible.
            courant.append(morceau)
            mots_courants += nb_mots

            if nb_mots > taille_max:
                enregistrer_chunk()

    enregistrer_chunk()
    return chunks, clotures_manquantes


def mots_sans_titres(texte):
    return sum(len(l.split()) for l in texte.split("\n") if not re.match(r"#{1,6} ", l))


# Coller un passage trop court (moins de 30 mots hors titres) au passage suivant
def fusionner(chunks, mini=30, maxi=TAILLE_MAX_MOTS):
    resultat = []
    for texte in chunks:
        if (resultat and mots_sans_titres(resultat[-1]) < mini
                and len((resultat[-1] + " " + texte).split()) <= maxi):
            resultat[-1] += "\n\n" + texte
        else:
            resultat.append(texte)
    return resultat


def decouper_corpus():
    """Découpe les documents sélectionnés en chunks citables -> data/processed/chunks.jsonl."""
    nb_chunks = 0
    nb_doublons = 0
    vus = set()  # suppression des passages identiques
    chunks_longs = []
    clotures_manquantes_total = 0

    with CHEMIN_SELECTION.open("r", encoding="utf-8") as entree, \
         CHEMIN_CHUNKS.open("w", encoding="utf-8") as sortie:

        for ligne in entree:
            if not ligne.strip():
                continue

            doc = json.loads(ligne)
            morceaux, clotures = decouper_document(doc["texte"])
            morceaux = fusionner(morceaux)
            clotures_manquantes_total += clotures

            for numero, morceau in enumerate(morceaux):
                cle = (doc["doc_id"], morceau)  # même page seulement : chaque source reste citable
                if cle in vus:
                    nb_doublons += 1
                    continue
                vus.add(cle)

                chunk = {
                    "chunk_id": f"{doc['doc_id']}::chunk_{numero}",
                    "doc_id": doc["doc_id"],
                    "titre": doc.get("titre", ""),
                    "categorie": doc.get("categorie", ""),
                    "url": doc.get("url", ""),
                    "citation_url": doc.get("citation_url", ""),
                    "texte": morceau,
                }

                sortie.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                nb_chunks += 1

                nb_mots = len(morceau.split())
                if nb_mots > TAILLE_MAX_MOTS:
                    chunks_longs.append((chunk["chunk_id"], nb_mots))

    return {
        "chunks créés": nb_chunks,
        "doublons supprimés": nb_doublons,
        f"chunks de plus de {TAILLE_MAX_MOTS} mots": len(chunks_longs),
        "blocs de code sans clôture": clotures_manquantes_total,
    }




# ======================================================================
# 7 bis. GRANDS TABLEAUX (code du notebook, inchangé)
# ======================================================================
def decouper_tableau(chunk):
    texte = chunk["texte"]

    # Ne traiter que les chunks qui dépassent la cible
    if len(texte.split()) <= TAILLE_MAX:
        return None

    lignes = texte.splitlines()
    lignes_non_vides = [ligne for ligne in lignes if ligne.strip()]
    indices_tableau = [
        i for i, ligne in enumerate(lignes)
        if ligne.strip().startswith("|")
    ]

    if len(indices_tableau) < 4:
        return None

    if len(indices_tableau) / max(len(lignes_non_vides), 1) < 0.7:
        return None

    # CORRIGÉ : ne pas découper si du texte (hors tableau) suit le début du tableau,
    # sinon ce texte serait perdu
    if any(
        ligne.strip() and not ligne.strip().startswith("|")
        for ligne in lignes[indices_tableau[0]:]
    ):
        return None

    debut_tableau = indices_tableau[0]
    prefixe = [ligne for ligne in lignes[:debut_tableau] if ligne.strip()]
    lignes_tableau = [lignes[i] for i in indices_tableau]

    # Détecter une ligne séparatrice Markdown après l'en-tête
    entete = []
    debut_donnees = 0
    if len(lignes_tableau) >= 2 and re.fullmatch(
        r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?",
        lignes_tableau[1].strip()
    ):
        entete = lignes_tableau[:2]
        debut_donnees = 2

    lignes_donnees = lignes_tableau[debut_donnees:]
    parties = []
    courant = list(entete)
    nb_mots = sum(len(ligne.split()) for ligne in prefixe + courant)

    for ligne in lignes_donnees:
        mots_ligne = len(ligne.split())

        if courant and nb_mots + mots_ligne > TAILLE_MAX and len(courant) > len(entete):
            parties.append(courant)
            courant = list(entete)
            nb_mots = sum(len(ligne.split()) for ligne in prefixe + courant)

        courant.append(ligne)
        nb_mots += mots_ligne

    if len(courant) > len(entete):
        parties.append(courant)

    return [
        "\n".join(prefixe + partie).strip()
        for partie in parties
    ]


def decouper_tables():
    """Découpe les chunks qui sont de très grands tableaux -> data/processed/chunks_tables.jsonl."""
    nb_avant = 0
    nb_apres = 0
    nb_tableaux_decoupes = 0
    nb_chunks_longs = 0

    with CHEMIN_CHUNKS.open("r", encoding="utf-8") as entree, \
         CHEMIN_CHUNKS_TABLES.open("w", encoding="utf-8") as sortie:

        for ligne in entree:
            if not ligne.strip():
                continue

            chunk = json.loads(ligne)
            nb_avant += 1
            morceaux = decouper_tableau(chunk)

            if morceaux:
                nb_tableaux_decoupes += 1
                for numero, morceau in enumerate(morceaux):
                    nouveau = dict(chunk)
                    nouveau["chunk_id"] = f"{chunk['chunk_id']}_table{numero}"
                    nouveau["texte"] = morceau
                    sortie.write(json.dumps(nouveau, ensure_ascii=False) + "\n")
                    nb_apres += 1
                    if len(morceau.split()) > TAILLE_MAX:
                        nb_chunks_longs += 1
            else:
                sortie.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                nb_apres += 1
                if len(chunk["texte"].split()) > TAILLE_MAX:
                    nb_chunks_longs += 1

    return {
        "chunks avant": nb_avant,
        "chunks après": nb_apres,
        "grands tableaux découpés": nb_tableaux_decoupes,
        f"chunks encore au-dessus de {TAILLE_MAX} mots": nb_chunks_longs,
    }


def tailles_chunks(seuils=(220, 300, 400, 500, 800)):
    """Combien de chunks dépassent chaque seuil (les blocs de code ne sont jamais coupés)."""
    tailles = [len(c["texte"].split()) for c in lire_jsonl(CHEMIN_CHUNKS_TABLES)]
    return {f"plus de {s} mots": sum(n > s for n in tailles) for s in seuils}


# ======================================================================
# ENCHAÎNEMENT COMPLET
# ======================================================================
def main():
    creer_dossiers()
    fichiers, commit = recuperer_corpus()
    print("Commit du corpus :", commit, "| fichiers :", len(fichiers),
          dict(Counter(p.suffix.lower() for p in fichiers)))

    manifest = creer_manifeste(fichiers, commit)
    print("Documents dans le manifeste :", len(manifest))

    raw_docs = copier_documents_bruts(manifest, commit)
    _, bilan = nettoyer_corpus(manifest, raw_docs)
    for cle, valeur in bilan.items():
        print(f"  {cle} : {valeur}")
    ALERTES.clear()

    selectionnes = selectionner_documents(manifest)
    print("Documents sélectionnés :", len(selectionnes))

    for nom, bilan in (("Découpage", decouper_corpus()), ("Tableaux", decouper_tables())):
        print(nom, ":", bilan)
    print("Tailles :", tailles_chunks())


if __name__ == "__main__":
    main()
