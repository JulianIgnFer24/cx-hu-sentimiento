"""Tests del recorte de cláusulas, genéricos y alineación (no requieren GPU)."""
from cxhu.temas.atribucion import align
from cxhu.temas.spans import clauses, is_generic


def _cl(t):
    return [t[s:e] for s, e in clauses(t)]


def test_clauses_plan_example():
    t = "la comida estaba rica, pero tardaron una hora en traerla y el mozo nos ignoró"
    assert _cl(t) == ["la comida estaba rica", "tardaron una hora en traerla", "el mozo nos ignoró"]


def test_clauses_questions():
    assert _cl("¿hacen envíos a Luján? ¿aceptan tarjeta?") == ["hacen envíos a Luján", "aceptan tarjeta"]


def test_y_enumeration_not_split():
    assert _cl("Los médicos y las enfermeras fueron excelentes") == ["Los médicos y las enfermeras fueron excelentes"]


def test_y_encima_single_separator():
    t = "La espera fue eterna y encima la enfermera me trató mal"
    assert _cl(t) == ["La espera fue eterna", "la enfermera me trató mal"]


def test_generic():
    assert is_generic("Excelente") and is_generic("Muy malo todo") and is_generic("10/10")
    assert not is_generic("Esperé tres horas en la guardia")


def test_align_maps_replacements_to_original():
    orig, pre = "hola @user 😡", "hola @usuario  emoji cara enojada emoji "
    start, end = align(pre, orig)
    i = pre.index("cara")
    assert orig[start[i]:end[i]] == "😡"
    assert orig[start[0]:end[3]] == "hola"
