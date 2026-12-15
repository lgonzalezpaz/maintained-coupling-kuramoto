#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
omml_equations.py
=================
Constructs native Microsoft Word Office Math Markup Language (OMML, `<m:oMathPara>`)
elements for all mathematical equations (1)-(18) and (S1)-(S6) in the manuscript,
Supplementary Material, and Cover Letter / Response to Reviewers.

Features physics/mathematics journal typography (Physical Review / BioSystems / JTB style):
- Cambria Math 12 pt display equations
- True stacked fractions (`<m:f>`)
- True N-ary summations (`∑`) and integrals (`∫`) with lower and upper limits (`<m:nary>`)
- Stretchy delimiters `( ... )`, `[ ... ]`, `| ... |`, `⟨ ... ⟩` (`<m:d>`)
- Upright roman operators and multi-letter subscripts (`d`, `i`, `exp`, `sin`, `cos`, etc.)
- Italic single-letter variables and Greek symbols
- Over-accents (`Ŝ`, `W̃`, `K̄`, `θ̇`, `ϕ̇`) via `<m:acc>`
- Optional `color_hex` parameter (e.g., 'CC0000') for change-tracked manuscripts
"""

from __future__ import annotations
from lxml import etree

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NSMAP = {"m": M_NS, "w": W_NS}


def _m(tag: str, **kwargs) -> etree._Element:
    el = etree.Element(f"{{{M_NS}}}{tag}", nsmap=NSMAP)
    for k, v in kwargs.items():
        el.set(f"{{{M_NS}}}{k}", v)
    return el


def _w(tag: str, **kwargs) -> etree._Element:
    el = etree.Element(f"{{{W_NS}}}{tag}", nsmap=NSMAP)
    for k, v in kwargs.items():
        el.set(f"{{{W_NS}}}{k}", v)
    return el


def m_run(
    text: str,
    upright: bool = False,
    bold: bool = False,
    size_half_pt: int = 24,
    color_hex: str | None = None,
) -> etree._Element:
    """Create an OMML math run `<m:r>` with Cambria Math font and optional color."""
    r = _m("r")
    mrPr = _m("rPr")
    if upright and bold:
        mrPr.append(_m("sty", val="b"))
    elif upright:
        mrPr.append(_m("nor"))
        mrPr.append(_m("sty", val="p"))
    elif bold:
        mrPr.append(_m("sty", val="bi"))
    r.append(mrPr)

    wrPr = _w("rPr")
    rFonts = _w("rFonts")
    rFonts.set(f"{{{W_NS}}}ascii", "Cambria Math")
    rFonts.set(f"{{{W_NS}}}hAnsi", "Cambria Math")
    rFonts.set(f"{{{W_NS}}}cs", "Cambria Math")
    wrPr.append(rFonts)
    sz = _w("sz")
    sz.set(f"{{{W_NS}}}val", str(size_half_pt))
    szCs = _w("szCs")
    szCs.set(f"{{{W_NS}}}val", str(size_half_pt))
    wrPr.append(sz)
    wrPr.append(szCs)
    if bold:
        wrPr.append(_w("b"))
    if color_hex:
        col = _w("color")
        col.set(f"{{{W_NS}}}val", color_hex)
        wrPr.append(col)
    r.append(wrPr)

    t = _m("t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    r.append(t)
    return r


def _append_items(container: etree._Element, items):
    if isinstance(items, (list, tuple)):
        for it in items:
            if it.getparent() is not None:
                raise ValueError(
                    f"OMML XML element <{it.tag.split('}')[-1]}> is already attached to <{it.getparent().tag.split('}')[-1]}>; construct a fresh element instead of reusing it."
                )
            container.append(it)
    else:
        if items.getparent() is not None:
            raise ValueError(
                f"OMML XML element <{items.tag.split('}')[-1]}> is already attached to <{items.getparent().tag.split('}')[-1]}>; construct a fresh element instead of reusing it."
            )
        container.append(items)


def m_sub(base, sub) -> etree._Element:
    sSub = _m("sSub")
    e = _m("e")
    _append_items(e, base)
    s = _m("sub")
    _append_items(s, sub)
    sSub.append(e)
    sSub.append(s)
    return sSub


def m_sup(base, sup) -> etree._Element:
    sSup = _m("sSup")
    e = _m("e")
    _append_items(e, base)
    s = _m("sup")
    _append_items(s, sup)
    sSup.append(e)
    sSup.append(s)
    return sSup


def m_subsup(base, sub, sup) -> etree._Element:
    sSubSup = _m("sSubSup")
    e = _m("e")
    _append_items(e, base)
    sb = _m("sub")
    _append_items(sb, sub)
    sp = _m("sup")
    _append_items(sp, sup)
    sSubSup.append(e)
    sSubSup.append(sb)
    sSubSup.append(sp)
    return sSubSup


def m_frac(num, den, bar_type: str = "bar") -> etree._Element:
    f = _m("f")
    fPr = _m("fPr")
    fPr.append(_m("type", val=bar_type))
    f.append(fPr)
    n = _m("num")
    _append_items(n, num)
    d = _m("den")
    _append_items(d, den)
    f.append(n)
    f.append(d)
    return f


def m_delim(inner, beg: str = "(", end: str = ")") -> etree._Element:
    d = _m("d")
    dPr = _m("dPr")
    dPr.append(_m("begChr", val=beg))
    dPr.append(_m("endChr", val=end))
    d.append(dPr)
    e = _m("e")
    _append_items(e, inner)
    d.append(e)
    return d


def m_nary(symbol: str, sub, sup, body, lim_loc: str = "undOvr") -> etree._Element:
    nary = _m("nary")
    naryPr = _m("naryPr")
    naryPr.append(_m("chr", val=symbol))
    naryPr.append(_m("limLoc", val=lim_loc))
    if sub is None:
        naryPr.append(_m("subHide", val="1"))
    if sup is None:
        naryPr.append(_m("supHide", val="1"))
    nary.append(naryPr)
    sb = _m("sub")
    if sub is not None:
        _append_items(sb, sub)
    sp = _m("sup")
    if sup is not None:
        _append_items(sp, sup)
    e = _m("e")
    _append_items(e, body)
    nary.append(sb)
    nary.append(sp)
    nary.append(e)
    return nary


def m_acc(base, chr_val: str = "\u0302") -> etree._Element:
    acc = _m("acc")
    accPr = _m("accPr")
    accPr.append(_m("chr", val=chr_val))
    acc.append(accPr)
    e = _m("e")
    _append_items(e, base)
    acc.append(e)
    return acc


def wrap_omath_para(elements: list[etree._Element]) -> etree._Element:
    oMathPara = _m("oMathPara")
    oMathParaPr = _m("oMathParaPr")
    oMathParaPr.append(_m("jc", val="center"))
    oMathPara.append(oMathParaPr)
    oMath = _m("oMath")
    for el in elements:
        if el.getparent() is not None:
            raise ValueError(
                f"OMML XML element <{el.tag.split('}')[-1]}> is already attached to <{el.getparent().tag.split('}')[-1]}>; construct a fresh element instead of reusing it."
            )
        oMath.append(el)
    oMathPara.append(oMath)
    return oMathPara


def build_equation_omml(eq_num: str, color_hex: str | None = None) -> etree._Element | None:
    """Return `<m:oMathPara>` for equation '(1)'..'(18)' or '(S1)'..'(S6)'."""
    key = eq_num.strip()

    def R(txt, upright=False, bold=False):
        return m_run(txt, upright=upright, bold=bold, color_hex=color_hex)

    if key == "(1)":
        abs_x = m_delim([m_sub(R("x"), R("i")), R(" − "), m_sub(R("x"), R("j"))], "|", "|")
        return wrap_omath_para([
            m_sub(R("d"), R("ij")),
            R(" = "),
            R("min", upright=True),
            m_delim([abs_x, R(",  1 − "), m_delim([m_sub(R("x"), R("i")), R(" − "), m_sub(R("x"), R("j"))], "|", "|")], "(", ")"),
        ])

    if key == "(2)":
        return wrap_omath_para([
            m_sub(R("P"), R("ij")),
            m_delim(R("t"), "(", ")"),
            R(" = "),
            m_frac([R("ρ"), m_delim(R("t"), "(", ")")], R("Z")),
            R(" "),
            R("exp", upright=True),
            m_delim([R("−"), m_frac(m_sub(R("d"), R("ij")), m_sub(R("λ"), R("space", upright=True)))], "(", ")"),
        ])

    if key == "(3)":
        return wrap_omath_para([
            m_sub(R("A"), [R("base", upright=True), R(",ij")]),
            R(" = "),
            m_sub(R("K"), R("0", upright=True)),
            R(" "),
            R("exp", upright=True),
            m_delim([R("−"), m_frac(m_sub(R("d"), R("ij")), m_sub(R("λ"), R("space", upright=True)))], "(", ")"),
            R(" "),
            m_sub(R("η"), R("ij")),
        ])

    if key == "(4)":
        summand = [
            m_sub(R("A"), R("ij")),
            m_delim(R("t"), "(", ")"),
            R(" "),
            R("sin", upright=True),
            m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")"),
        ]
        return wrap_omath_para([
            R("d", upright=True),
            m_sub(R("θ"), R("i")),
            R(" = "),
            m_delim([
                m_sub(R("ω"), R("i")),
                R(" + "),
                m_frac(R("1", upright=True), m_sub(R("N"), R("pop", upright=True))),
                R(" "),
                m_nary("∑", [R("j"), R("=", upright=True), R("1", upright=True)], R("N"), summand),
                R(" + "),
                m_sub(R("I"), [R("ext", upright=True), R(",i")]),
                m_delim(R("t"), "(", ")"),
            ], "[", "]"),
            R(" "),
            R("d", upright=True),
            R("t + σ "),
            R("d", upright=True),
            m_sub(R("W"), R("i")),
            m_delim(R("t"), "(", ")"),
        ])

    if key == "(5)":
        return wrap_omath_para([
            m_sub(R("A"), R("ij")),
            m_delim(R("t"), "(", ")"),
            R(" = "),
            m_sub(R("A"), [R("base", upright=True), R(",ij")]),
            R(" + "),
            m_sub(R("K"), [R("cross", upright=True), R(",ij")]),
            m_delim(R("t"), "(", ")"),
            R(" "),
            m_sub(R("C"), R("ij")),
        ])

    if key == "(6)":
        return wrap_omath_para([
            m_frac([R("d", upright=True), m_sub(R("K"), [R("cross", upright=True), R(",ij")])], [R("d", upright=True), R("t")]),
            R(" = η "),
            R("cos", upright=True),
            m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")"),
            R(" − "),
            m_sub(R("λ"), R("K")),
            R(" "),
            m_sub(R("K"), [R("cross", upright=True), R(",ij")]),
        ])

    if key == "(7)":
        inner_exp = [
            R("exp", upright=True),
            m_delim([R("i", upright=True), m_delim([m_subsup(R("θ"), R("j"), R("(μ)")), R(" − "), m_subsup(R("θ"), R("j"), R("(ν)"))], "(", ")")], "[", "]"),
        ]
        return wrap_omath_para([
            m_sub(R("O"), R("μν")),
            R(" = "),
            m_frac(R("1", upright=True), R("N")),
            R(" "),
            m_delim([m_nary("∑", [R("j"), R("=", upright=True), R("1", upright=True)], R("N"), inner_exp)], "|", "|"),
        ])

    if key == "(8)":
        avg_lhs = m_sub(m_delim([R("cos", upright=True), m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")")], "⟨", "⟩"), R("τ"))
        integrand = [R("cos", upright=True), m_delim([m_sub(R("θ"), R("j")), m_delim(R("s"), "(", ")"), R(" − "), m_sub(R("θ"), R("i")), m_delim(R("s"), "(", ")")], "[", "]"), R(" "), R("d", upright=True), R("s")]
        return wrap_omath_para([avg_lhs, R(" = "), m_frac(R("1", upright=True), R("τ")), R(" "), m_nary("∫", R("t−τ"), R("t"), integrand, lim_loc="subSup")])

    if key == "(9)":
        avg_term = m_sub(m_delim([R("cos", upright=True), m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")")], "⟨", "⟩"), R("τ"))
        return wrap_omath_para([
            m_subsup(R("P"), R("ij"), R("create", upright=True)),
            R(" = "),
            m_sub(R("α"), R("create", upright=True)),
            R(" "),
            R("H"),
            m_delim([avg_term, R(" − "), m_subsup(R("θ"), R("thr", upright=True), R("create", upright=True))], "(", ")"),
        ])

    if key == "(10)":
        avg_term = m_sub(m_delim([R("cos", upright=True), m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")")], "⟨", "⟩"), R("τ"))
        return wrap_omath_para([
            m_subsup(R("P"), R("ij"), R("delete", upright=True)),
            R(" = "),
            m_sub(R("α"), R("delete", upright=True)),
            R(" "),
            R("H"),
            m_delim([m_subsup(R("θ"), R("thr", upright=True), R("delete", upright=True)), R(" − "), avg_term], "(", ")"),
        ])

    if key == "(11)":
        return wrap_omath_para([
            R("E"),
            m_delim(m_sub(R("t"), R("2", upright=True)), "(", ")"),
            R(" ⊂ E"),
            m_delim(m_sub(R("t"), R("1", upright=True)), "(", ")"),
            R("    ∀ "),
            m_sub(R("t"), R("2", upright=True)),
            R(" > "),
            m_sub(R("t"), R("1", upright=True)),
        ])

    if key == "(12)":
        def make_den_k():
            return [m_sub(R("k"), R("i")), m_delim([m_sub(R("k"), R("i")), R(" − 1")], "(", ")")]

        num_bin = m_sub(m_delim(m_sup(R("B"), R("3", upright=True)), "(", ")"), R("ii"))
        w_tilde = m_acc(R("W"), "\u0303")
        num_wgt = m_sub(
            m_delim(
                m_sup(m_delim(m_sup(w_tilde, R("[1/3]", upright=True)), "(", ")"), R("3", upright=True)),
                "[",
                "]",
            ),
            R("ii"),
        )
        return wrap_omath_para([
            m_sub(R("C"), R("binary", upright=True)),
            R(" = "),
            m_frac(R("1", upright=True), R("N")),
            R(" "),
            m_nary("∑", [R("i"), R("=", upright=True), R("1", upright=True)], R("N"), m_frac(num_bin, make_den_k())),
            R(" ,      "),
            m_sub(R("C"), R("weighted", upright=True)),
            R(" = "),
            m_frac(R("1", upright=True), R("N")),
            R(" "),
            m_nary("∑", [R("i"), R("=", upright=True), R("1", upright=True)], R("N"), m_frac(num_wgt, make_den_k())),
        ])

    if key == "(13)":
        return wrap_omath_para([
            m_sub(R("r"), R("global", upright=True)),
            m_delim(R("t"), "(", ")"),
            R(" "),
            R("exp", upright=True),
            m_delim([R("i", upright=True), R("Φ"), m_delim(R("t"), "(", ")")], "[", "]"),
            R(" = "),
            m_frac(R("1", upright=True), R("N")),
            R(" "),
            m_nary("∑", [R("j"), R("=", upright=True), R("1", upright=True)], R("N"),
                   [R("exp", upright=True), m_delim([R("i", upright=True), m_sub(R("θ"), R("j")), m_delim(R("t"), "(", ")")], "[", "]")]),
        ])

    if key == "(14)":
        # I_{inter,i}(t) = K_{tot} / ((M - 1) N_{pop}) sum_{q != p(i)} sum_{j in P_q} sin(theta_j - theta_i)
        inner_sum = m_nary(
            "∑",
            [R("j∈"), m_sub(R("P"), R("q"))],
            None,
            [R("sin", upright=True), m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")")],
        )
        outer_sum = m_nary("∑", R("q≠p(i)"), None, inner_sum)
        return wrap_omath_para([
            m_sub(R("I"), [R("inter", upright=True), R(",i")]),
            m_delim(R("t"), "(", ")"),
            R(" = "),
            m_frac(
                m_sub(R("K"), R("tot", upright=True)),
                [m_delim([R("M − 1")], "(", ")"), R(" "), m_sub(R("N"), R("pop", upright=True))],
            ),
            R(" "),
            outer_sum,
        ])

    if key == "(15)":
        # ITE(sigma) = [I(s(t); s_hat(t)) / H(s(t))] * <r_within(t)>_t
        s_hat = m_acc(R("s"), "\u0302")
        mi_num = [R("I"), m_delim([R("s"), m_delim(R("t"), "(", ")"), R("; "), s_hat, m_delim(R("t"), "(", ")")], "(", ")")]
        h_den = [R("H"), m_delim([R("s"), m_delim(R("t"), "(", ")")], "(", ")")]
        rw_avg = m_sub(m_delim([m_sub(R("r"), R("within", upright=True)), m_delim(R("t"), "(", ")")], "⟨", "⟩"), R("t"))
        return wrap_omath_para([
            R("ITE", upright=True),
            m_delim(R("σ"), "(", ")"),
            R(" = "),
            m_frac(mi_num, h_den),
            R(" · "),
            rw_avg,
        ])

    if key == "(16)":
        # E(theta) = -1/(2N) sum_i sum_j A_ij cos(theta_j - theta_i)
        inner_sum = m_nary(
            "∑",
            [R("j"), R("=", upright=True), R("1", upright=True)],
            R("N"),
            [m_sub(R("A"), R("ij")), R(" "), R("cos", upright=True), m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")")],
        )
        return wrap_omath_para([
            R("E"),
            m_delim(R("θ", bold=True), "(", ")"),
            R(" = −"),
            m_frac(R("1", upright=True), [R("2", upright=True), R("N")]),
            R(" "),
            m_nary("∑", [R("i"), R("=", upright=True), R("1", upright=True)], R("N"), inner_sum),
        ])

    if key == "(17)":
        s_hat = m_acc(R("S"), "\u0302")
        return wrap_omath_para([
            m_sub(R("τ"), R("RMST", upright=True)),
            m_delim(m_sub(R("T"), R("max", upright=True)), "(", ")"),
            R(" = "),
            m_nary("∫", R("0", upright=True), m_sub(R("T"), R("max", upright=True)), [s_hat, m_delim(R("t"), "(", ")"), R(" "), R("d", upright=True), R("t")], lim_loc="subSup"),
        ])

    if key == "(18)":
        return wrap_omath_para([
            R("ln", upright=True),
            R(" "),
            m_sub(R("τ"), R("RMST", upright=True)),
            m_delim(R("σ"), "(", ")"),
            R(" = a + "),
            m_frac([R("2", upright=True), R(" Δ"), m_sub(R("E"), R("eff", upright=True))], m_sup(R("σ"), R("2", upright=True))),
        ])

    # Supplementary Equations (S1)-(S6)
    if key == "(S1)":
        return wrap_omath_para([
            m_sub(R("A"), R("0", upright=True)),
            R(" = "),
            R("max", upright=True),
            m_delim([R("B, "), m_sup(R("B"), R("⊤", upright=True))], "(", ")"),
            R(" ,   "),
            m_sub(R("A"), R("0,ii")),
            R(" = 0 ,   ρ"),
            m_delim(R("t"), "(", ")"),
            R(" = "),
            m_frac(R("1", upright=True), [R("N"), m_delim(R("N − 1"), "(", ")")]),
            R(" "),
            m_nary("∑", R("i≠j"), None, [R("1", upright=True, bold=True), m_delim([m_sub(R("A"), R("ij")), m_delim(R("t"), "(", ")"), R(" > 0")], "(", ")")]),
        ])

    if key == "(S2)":
        # s_ij^comp = A_ij / (d_ij + 0.05) ,  s_ij^phase = <cos(theta_j - theta_i)>_tau
        avg_cos = m_sub(m_delim([R("cos", upright=True), m_delim([m_sub(R("θ"), R("j")), R(" − "), m_sub(R("θ"), R("i"))], "(", ")")], "⟨", "⟩"), R("τ"))
        return wrap_omath_para([
            m_subsup(R("s"), R("ij"), R("comp", upright=True)),
            R(" = "),
            m_frac(m_sub(R("A"), R("ij")), [m_sub(R("d"), R("ij")), R(" + 0.05")]),
            R(" ,     "),
            m_subsup(R("s"), R("ij"), R("phase", upright=True)),
            R(" = "),
            avg_cos,
        ])

    if key == "(S3)":
        # M_disyn(B) = 1/2 sum_{i != j} B_ij (B^2)_ij = 1/2 Tr(B^3)
        return wrap_omath_para([
            m_sub(R("M"), R("disyn", upright=True)),
            m_delim(R("B"), "(", ")"),
            R(" = "),
            m_frac(R("1", upright=True), R("2", upright=True)),
            R(" "),
            m_nary("∑", R("i≠j"), None, [m_sub(R("B"), R("ij")), R(" "), m_sub(m_delim(m_sup(R("B"), R("2", upright=True)), "(", ")"), R("ij"))]),
            R(" = "),
            m_frac(R("1", upright=True), R("2", upright=True)),
            R(" "),
            R("Tr", upright=True),
            m_delim(m_sup(R("B"), R("3", upright=True)), "(", ")"),
        ])

    if key == "(S4)":
        return wrap_omath_para([
            m_sup(R("m"), R("(μ)")),
            R(" = "),
            m_delim([
                m_frac(R("1", upright=True), R("N")),
                R(" "),
                m_nary("∑", [R("j"), R("=", upright=True), R("1", upright=True)], R("N"),
                       [m_subsup(R("ξ"), R("j"), R("(μ)")), R(" "), R("exp", upright=True), m_delim([R("i", upright=True), m_sub(R("θ"), R("j"))], "(", ")")]),
            ], "|", "|"),
        ])

    if key == "(S5)":
        # SNR_read = <|phi_dot_unprobed(t)|>_probe / SD_base(phi_dot_unprobed) ,  K_pin = K_intra,eff + K_bar_cross
        phi_dot_num = m_acc(R("ϕ"), "\u0307")
        phi_dot_den = m_acc(R("ϕ"), "\u0307")
        k_bar = m_acc(R("K"), "\u0304")
        num_s = m_sub(m_delim(m_delim([m_sub(phi_dot_num, R("unprobed", upright=True)), m_delim(R("t"), "(", ")")], "|", "|"), "⟨", "⟩"), R("probe", upright=True))
        den_s = [R("SD", upright=True), m_sub(m_delim(m_sub(phi_dot_den, R("unprobed", upright=True)), "(", ")"), R("base", upright=True))]
        return wrap_omath_para([
            m_sub(R("SNR", upright=True), R("read", upright=True)),
            R(" = "),
            m_frac(num_s, den_s),
            R(" ,     "),
            m_sub(R("K"), R("pin", upright=True)),
            R(" = "),
            m_sub(R("K"), R("intra,eff", upright=True)),
            R(" + "),
            m_sub(k_bar, R("cross", upright=True)),
        ])

    if key == "(S6)":
        # U_eff(theta) = E(theta) - 1/N sum_i omega_i theta_i ,   Var[S_hat(t)] = S_hat(t)^2 sum_{t_k <= t} d_k / (n_k (n_k - d_k))
        s_hat_lhs = m_acc(R("S"), "\u0302")
        s_hat_rhs = m_acc(R("S"), "\u0302")
        return wrap_omath_para([
            m_sub(R("U"), R("eff", upright=True)),
            m_delim(R("θ", bold=True), "(", ")"),
            R(" = E"),
            m_delim(R("θ", bold=True), "(", ")"),
            R(" − "),
            m_frac(R("1", upright=True), R("N")),
            R(" "),
            m_nary("∑", [R("i"), R("=", upright=True), R("1", upright=True)], R("N"), [m_sub(R("ω"), R("i")), m_sub(R("θ"), R("i"))]),
            R(" ,    "),
            R("Var", upright=True),
            m_delim([s_hat_lhs, m_delim(R("t"), "(", ")")], "[", "]"),
            R(" = "),
            m_sup(s_hat_rhs, R("2", upright=True)),
            m_delim(R("t"), "(", ")"),
            R(" "),
            m_nary(
                "∑",
                [m_sub(R("t"), R("k")), R(" ≤ "), R("t")],
                None,
                m_frac(m_sub(R("d"), R("k")), [m_sub(R("n"), R("k")), m_delim([m_sub(R("n"), R("k")), R(" − "), m_sub(R("d"), R("k"))], "(", ")")]),
            ),
        ])

    return None
