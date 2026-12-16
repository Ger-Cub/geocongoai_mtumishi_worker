"""Bounded diagnostics for tool observations and interactive recovery."""
from datetime import date, timedelta

from geocongoai.gundua_engine.analysis import _default_datetime_range

NO_SCENE = "Aucune acquisition Sentinel-2 sous 20 % de nuages"
SUMMARY_ONLY = "Résumez les résultats disponibles sans relancer le traitement."

# Only diagnostics produced by known SDK checks may be replayed as text.
_REASONS = {
    NO_SCENE: ("no_clear_scene", "Essayer une autre période avec accord, garder la zone et le seuil de 20 %."),
    "Trop de scènes, réduire la période ou l’emprise": ("too_many_scenes", "Proposer un intervalle plus court."),
    "Aucun pixel analysable": ("no_valid_pixels", "Vérifier les masques et proposer une autre date."),
    "Emprise WGS84 hors domaine UTM": ("invalid_extent", "Demander les limites en longitude puis latitude."),
    "Dates inversées": ("reversed_dates", "Corriger l’ordre des bornes de la période."),
}


def gundua_failure(message, period=None):
    if not isinstance(message, str) or message not in _REASONS:
        return None
    code, suggestion = _REASONS[message]
    result = dict(status="error", error=message, error_code=code, adjustment=suggestion)
    if period:
        try:
            start, _, end = period.partition("/")
            first, last = (date.fromisoformat(part.split("T")[0]) for part in (start, end or start))
            result["period"] = f"{first}/{last}"
        except (AttributeError, ValueError):
            pass
    return result


def analyze_with_diagnostics(analyze, analysis_type, bbox, period, months, root):
    # Resolve relative dates once, including when a provider omits datetime.
    if analysis_type != "lineaments" and not period:
        period = _default_datetime_range(months)
    try:
        return analyze(analysis_type, bbox, period, months, output_dir=root)
    except ValueError as exc:
        failure = gundua_failure(str(exc), period)
        if not failure:
            raise
        if failure["error_code"] != "reversed_dates" or "period" not in failure:
            return failure
        # A single deterministic correction preserves both requested dates.
        first, last = failure["period"].split("/")
        if first <= last:
            return failure
        corrected = f"{last}/{first}"
        try:
            return analyze(analysis_type, bbox, corrected, months, output_dir=root)
        except ValueError as retry_error:
            second = gundua_failure(str(retry_error), corrected)
            if not second:
                raise
            return second


def data_question(failure):
    period = failure.get("period")
    code = failure["error_code"]
    question = failure["error"] + (f" sur la période {period}." if period else ".")
    options = []
    if code == "no_clear_scene":
        question += " La recherche n’a trouvé aucune scène admissible. Aucun indice n’a été calculé par cette étape."
        if period:
            first, last = (date.fromisoformat(d) for d in period.split("/"))
            days = (last - first).days + 1
            if 0 < days < first.toordinal():
                earlier = f"{first - timedelta(days=days)}/{first - timedelta(days=1)}"
                options.append(f"Relancer la même analyse sur la même zone du {earlier} en gardant le seuil de 20 %.")
        options.append("Vérifier les acquisitions disponibles sur cette zone avant de relancer le calcul.")
    elif code == "too_many_scenes":
        options.append("Proposer une période plus courte à valider avant le calcul.")
    elif code == "no_valid_pixels":
        options.append("Vérifier les masques de qualité avant de choisir une autre date.")
    if code != "invalid_extent":
        options.append("Je vais préciser une autre période.")
    options.extend(["Je vais vérifier les coordonnées de la zone.", SUMMARY_ONLY])
    return {"question": question + " Comment souhaitez-vous poursuivre ?", "options": options}
