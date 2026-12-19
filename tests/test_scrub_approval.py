"""Scrub false-approval openers — discourse markers must not wipe a turn (Neon).

Multilingual: NL/EN/FR/DE openers + replacement in the same language.
"""
from policy import (
    scrub_false_approval,
    approval_allowed,
    detect_reply_lang,
    scrub_opener,
)


def _j(verdict="uncertain", claim="unverified", **kw):
    return {"verdict": verdict, "claim": claim, **kw}


def test_discourse_goed_comma_not_scrubbed():
    """'Goed, we gaan…' is a setup marker, not approval."""
    t = "Goed, we gaan die twee regels echt doorgronden. Wat is eco?"
    out, did = scrub_false_approval(t, _j())
    assert did is False
    assert out == t


def test_dat_klopt_scrubbed_when_unverified():
    t = "Dat klopt: 6 A is batterijvermogen. Wat denk je verder?"
    out, did = scrub_false_approval(t, _j("uncertain", "unverified"))
    assert did is True
    assert out.startswith("Dat kan ik op basis van de bron niet bevestigen.")
    assert "Wat denk je verder?" in out


def test_dat_klopt_scrubbed_hard_on_false_claim():
    t = "Dat klopt helemaal. De zon is verplicht bij Boost."
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is True
    assert out.startswith("Die bewering houdt zo niet stand")


def test_en_thats_right_scrubbed_to_english_opener():
    t = "That's right: the packs feed the car without solar. What next?"
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is True
    assert out.startswith("That claim does not hold up according to the source.")
    assert "What next?" in out


def test_en_abstain_opener():
    t = "You're right about the limit. Can you say more?"
    out, did = scrub_false_approval(t, _j("uncertain", "unverified"))
    assert did is True
    assert out.startswith("I cannot confirm that on the basis of the source.")


def test_fr_reject_opener():
    t = "Tu as raison: le mode exige le soleil. Et après?"
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is True
    assert out.startswith("Cette affirmation ne tient pas selon la source.")
    assert "Et après?" in out


def test_de_reject_opener():
    t = "Das stimmt: ohne Sonne kein Boost. Was folgt?"
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is True
    assert out.startswith("Diese Behauptung hält laut Quelle so nicht stand.")
    assert "Was folgt?" in out


def test_never_wipe_whole_turn():
    """Single-sentence approval with no remainder → leave text alone."""
    t = "Dat klopt."
    out, did = scrub_false_approval(t, _j())
    assert did is False
    assert out == t


def test_goed_zo_still_scrubbed():
    t = "Goed zo. Dat is precies de regel. En verder?"
    out, did = scrub_false_approval(t, _j())
    assert did is True
    assert "En verder?" in out


def test_approval_allowed_on_correct():
    assert approval_allowed(_j("correct", "true")) is True
    assert approval_allowed(_j("incorrect", "false")) is False


def test_meta_phrase_not_scrubbed():
    t = "Je blijft die vraag herhalen. Laten we één feit nemen."
    out, did = scrub_false_approval(t, _j())
    assert did is False
    assert out == t


def test_detect_reply_lang_basic():
    assert detect_reply_lang("Dat klopt volgens de bron niet.") == "nl"
    assert detect_reply_lang("That's right according to the source.") == "en"
    assert detect_reply_lang("Tu as raison selon la source.") == "fr"
    assert detect_reply_lang("Das stimmt laut der Quelle.") == "de"


def test_scrub_opener_table():
    assert "bron" in scrub_opener("reject", "nl").lower()
    assert "source" in scrub_opener("reject", "en").lower()
    assert "source" in scrub_opener("reject", "fr").lower()
    assert "quelle" in scrub_opener("reject", "de").lower()


# ---------------------------------------------------------------------------
# Phase-24: soft praise of a false claim must scrub (generic patterns only)
# ---------------------------------------------------------------------------

def test_goed_je_hebt_scherp_scrubbed_on_false():
    """Phase-24 leak: 'Goed, je hebt … scherp: <false claim>' must not pass."""
    t = (
        "Goed, je hebt de voorwaarde nu scherp: zon is essentieel. "
        "Nu een toepassing: mag de auto laden bij 500 W?"
    )
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is True
    assert out.startswith("Die bewering houdt zo niet stand")
    assert "Nu een toepassing" in out
    # Must not keep the praise opener
    assert not out.lower().startswith("goed,")


def test_je_hebt_scherp_alone_scrubbed_on_false():
    t = (
        "Je hebt de regel nu scherp: zonder zon geen start. "
        "Wat gebeurt er als de packs nog vol zijn?"
    )
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is True
    assert out.startswith("Die bewering houdt zo niet stand")
    assert "packs" in out.lower() or "Wat gebeurt" in out


def test_en_good_you_have_sharp_scrubbed():
    t = (
        "Good, you have the condition sharp: solar is required. "
        "What if packs are at 40%?"
    )
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is True
    assert out.startswith("That claim does not hold up according to the source.")
    assert "40%" in out or "What if" in out


def test_discourse_goed_we_still_safe_on_false_claim():
    """Discourse marker must survive even when claim is false."""
    t = "Goed, we kijken naar de volgende regel in de bron. Wat staat er over de packs?"
    out, did = scrub_false_approval(t, _j("incorrect", "false"))
    assert did is False
    assert out == t


def test_partial_unverified_blocks_scherp_praise():
    """partial + unverified must not unlock soft praise either."""
    t = (
        "Goed, je hebt de kern nu scherp: de packs bepalen alles. "
        "Kun je dat in één zin zeggen?"
    )
    out, did = scrub_false_approval(t, _j("partial", "unverified"))
    assert did is True
    assert not out.lower().startswith("goed,")
    assert "Kun je dat" in out
