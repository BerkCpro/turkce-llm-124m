"""Minimal & Güvenli Tool Calling Runtime (`calc(...)`, `tarih()`, `saat()`).

124M ölçeğindeki dil modellerinin aritmetik ve güncel zaman sınırlarını aşmak için:
- Model `<tool>calc(47 + 89)</tool>` veya `<tool>tarih()</tool>` üretir.
- Runtime, `eval()` KULLANMADAN güvenli Python `ast` ayrıştırıcısı ile ifadeyi çözer.
- Sonucu `<result>136</result>` etiketiyle modele geri besler.
"""

from __future__ import annotations

import ast
import operator
import re
from datetime import datetime, timezone, timedelta

# Sadece güvenli aritmetik operatörler (kod enjeksiyonu imkânsız)
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

TOOL_CALL_RE = re.compile(r"<tool>\s*(.*?)\s*</tool>", re.DOTALL)
TR_MONTHS = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]
TR_DAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]


def safe_calc(expr: str) -> str:
    """Yalnızca temel aritmetik ifadeleri güvenli AST ile hesaplar."""
    cleaned = expr.strip().replace(",", ".").replace("×", "*").replace("÷", "/")
    if len(cleaned) > 80:
        return "Hata: ifade çok uzun"
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return "Hata: geçersiz ifade"

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and (abs(left) > 1e6 or abs(right) > 20):
                raise ValueError("üs sınırı aşıldı")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("sıfıra bölme")
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"desteklenmeyen ifade: {type(node).__name__}")

    try:
        val = _eval(tree)
    except Exception as exc:
        return f"Hata: {exc}"

    if abs(val - round(val)) < 1e-9 and abs(val) < 1e15:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def execute_tool(call_str: str) -> str:
    """Tek bir tool çağrısını (`calc(...)`, `tarih()`, `saat()`) güvenli çalıştırır."""
    s = call_str.strip()
    m_calc = re.match(r"^calc\((.*)\)$", s, re.DOTALL)
    if m_calc:
        return safe_calc(m_calc.group(1))

    now_tr = datetime.now(timezone(timedelta(hours=3)))
    if s in ("tarih()", "tarih"):
        return f"{now_tr.day} {TR_MONTHS[now_tr.month - 1]} {now_tr.year}, {TR_DAYS[now_tr.weekday()]}"
    if s in ("saat()", "saat"):
        return f"{now_tr.hour:02d}:{now_tr.minute:02d}"
    return f"Hata: bilinmeyen araç ({s})"
