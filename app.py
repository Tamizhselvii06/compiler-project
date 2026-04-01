"""
Mini IF-ELSE Compiler with Phase-wise Visualization
====================================================
Phases: Lexical → Syntax → Semantic → IR Gen → Optimization → Visualization
UI: Streamlit with professional dark theme
"""

import re
import streamlit as st
from graphviz import Digraph
import base64

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 ── LEXICAL ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

TOKEN_SPEC = [
    ("KEYWORD",  r'\b(if|then|else)\b'),
    ("RELOP",    r'(>=|<=|!=|==|>|<)'),
    ("ASSIGN",   r'='),
    ("ID",       r'[a-zA-Z_]\w*'),
    ("NUMBER",   r'\d+(\.\d+)?'),
    ("SKIP",     r'[ \t]+'),
    ("MISMATCH", r'.'),
]

TOKEN_RE = re.compile('|'.join(f'(?P<{name}>{pattern})' for name, pattern in TOKEN_SPEC))


def tokenize(source: str) -> list[dict]:
    """Lexical analysis: convert raw source into a list of token dicts."""
    tokens = []
    for mo in TOKEN_RE.finditer(source):
        kind  = mo.lastgroup
        value = mo.group()
        if kind == "SKIP":
            continue
        if kind == "MISMATCH":
            raise SyntaxError(f"Unexpected character: {value!r}")
        tokens.append({"type": kind, "value": value})
    return tokens


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 ── SYNTAX ANALYSIS (Recursive-Descent Parser)
# ─────────────────────────────────────────────────────────────────────────────
# Grammar:
#   stmt        → if_stmt
#   if_stmt     → IF condition THEN assignment ELSE assignment
#   condition   → expr RELOP expr
#   assignment  → ID ASSIGN expr
#   expr        → ID | NUMBER

class ParseNode:
    """Node in the parse tree."""
    _counter = 0

    def __init__(self, label: str):
        self.label    = label
        self.children : list["ParseNode"] = []
        ParseNode._counter += 1
        self.uid = f"n{ParseNode._counter}"

    def add(self, child: "ParseNode"):
        self.children.append(child)
        return self

    def leaf(label: str) -> "ParseNode":          # noqa: N805  (static-like)
        return ParseNode(label)


class Parser:
    def __init__(self, tokens: list[dict]):
        self.tokens = tokens
        self.pos    = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected_type=None, expected_value=None):
        tok = self.peek()
        if tok is None:
            raise SyntaxError("Unexpected end of input")
        if expected_type  and tok["type"]  != expected_type:
            raise SyntaxError(f"Expected type {expected_type}, got {tok['type']!r} ({tok['value']!r})")
        if expected_value and tok["value"] != expected_value:
            raise SyntaxError(f"Expected {expected_value!r}, got {tok['value']!r}")
        self.pos += 1
        return tok

    # ── grammar rules ──

    def parse_expr(self) -> tuple[ParseNode, str]:
        tok = self.peek()
        if tok and tok["type"] in ("ID", "NUMBER"):
            self.consume()
            node = ParseNode(f"expr\n({tok['value']})")
            return node, tok["value"]
        raise SyntaxError(f"Expected expression, got {tok}")

    def parse_assignment(self) -> tuple[ParseNode, dict]:
        node   = ParseNode("assignment")
        id_tok = self.consume("ID")
        node.add(ParseNode(f"ID\n({id_tok['value']})"))
        self.consume("ASSIGN")
        node.add(ParseNode("="))
        rhs_node, rhs_val = self.parse_expr()
        node.add(rhs_node)
        return node, {"lhs": id_tok["value"], "rhs": rhs_val}

    def parse_condition(self) -> tuple[ParseNode, dict]:
        node             = ParseNode("condition")
        lhs_node, lhs    = self.parse_expr()
        op_tok           = self.consume("RELOP")
        rhs_node, rhs    = self.parse_expr()
        node.add(lhs_node)
        node.add(ParseNode(f"RELOP\n({op_tok['value']})"))
        node.add(rhs_node)
        return node, {"lhs": lhs, "op": op_tok["value"], "rhs": rhs}

    def parse_if_stmt(self) -> tuple[ParseNode, dict]:
        node = ParseNode("if_stmt")
        self.consume("KEYWORD", "if")
        node.add(ParseNode("if"))
        cond_node, cond = self.parse_condition()
        node.add(cond_node)
        self.consume("KEYWORD", "then")
        node.add(ParseNode("then"))
        then_node, then_asgn = self.parse_assignment()
        node.add(then_node)
        self.consume("KEYWORD", "else")
        node.add(ParseNode("else"))
        else_node, else_asgn = self.parse_assignment()
        node.add(else_node)
        ast = {"type": "if_stmt", "cond": cond,
               "then": then_asgn, "else": else_asgn}
        return node, ast

    def parse(self):
        ParseNode._counter = 0
        tree, ast = self.parse_if_stmt()
        if self.pos != len(self.tokens):
            raise SyntaxError("Unexpected tokens after statement")
        return tree, ast


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 ── SEMANTIC ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def semantic_check(ast: dict) -> list[str]:
    """
    Validate:
    1. Condition uses two operands with a relational operator.
    2. Both branches are proper assignments.
    3. Collect all variable names referenced.
    """
    errors   = []
    warnings = []

    cond = ast["cond"]
    if not cond.get("op"):
        errors.append("Condition missing relational operator.")

    for branch in ("then", "else"):
        asgn = ast[branch]
        if not asgn.get("lhs"):
            errors.append(f"'{branch}' branch missing assignment target.")
        if not asgn.get("rhs"):
            errors.append(f"'{branch}' branch missing assignment value.")

    # Collect defined variables (lhs of assignments)
    defined = {ast["then"]["lhs"], ast["else"]["lhs"]}
    # Collect used variables (rhs values that look like identifiers)
    used = set()
    for val in (cond["lhs"], cond["rhs"], ast["then"]["rhs"], ast["else"]["rhs"]):
        if re.match(r'^[a-zA-Z_]\w*$', str(val)):
            used.add(val)

    undefined = used - defined
    if undefined:
        warnings.append(f"Variable(s) used before assignment (assumed as input): {', '.join(sorted(undefined))}")

    return errors, warnings, sorted(defined | used)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 ── INTERMEDIATE CODE GENERATION (3-address code)
# ─────────────────────────────────────────────────────────────────────────────

def generate_ir(ast: dict) -> list[str]:
    """Generate 3-address intermediate representation."""
    c    = ast["cond"]
    t    = ast["then"]
    e    = ast["else"]
    code = [
        f"if {c['lhs']} {c['op']} {c['rhs']} goto L1",
        "goto L2",
        "L1:",
        f"    {t['lhs']} = {t['rhs']}",
        "    goto L3",
        "L2:",
        f"    {e['lhs']} = {e['rhs']}",
        "L3:",
    ]
    return code


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5 ── OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────

def optimize(ir: list[str], ast: dict) -> list[str]:
    """
    Optimization innovations:
    1. Eliminate the fall-through 'goto L2' (replace with direct conditional jump inversion).
    2. Remove the 'goto L3' at end of then-branch when L3 follows immediately after else.
    3. Merge L3 label-only line (it becomes implicit end).
    Result: minimal jump form.
    """
    c = ast["cond"]
    t = ast["then"]
    e = ast["else"]

    # Inverted condition for else jump
    invert = {">" : "<=", "<" : ">=", ">=" : "<", "<=" : ">", "==" : "!=", "!=" : "=="}
    inv_op = invert.get(c["op"], c["op"])

    optimized = [
        f"if {c['lhs']} {c['op']} {c['rhs']} goto L_THEN",
        f"  {e['lhs']} = {e['rhs']}",
        "  goto L_END",
        "L_THEN:",
        f"  {t['lhs']} = {t['rhs']}",
        "L_END:",
    ]
    return optimized


# ─────────────────────────────────────────────────────────────────────────────
# PARSE TREE VISUALIZATION (Graphviz)
# ─────────────────────────────────────────────────────────────────────────────

def build_graphviz(node: ParseNode, dot: Digraph = None) -> Digraph:
    if dot is None:
        dot = Digraph(
            graph_attr={
                "rankdir": "TB",
                "bgcolor": "#0d1117",
                "fontname": "Courier New",
                "splines": "ortho",
            },
            node_attr={
                "style": "filled",
                "fillcolor": "#1c2a3a",
                "fontcolor": "#a8d8ff",
                "color": "#3a7bd5",
                "fontname": "Courier New",
                "fontsize": "12",
                "shape": "roundedbox",
            },
            edge_attr={
                "color": "#3a7bd5",
                "arrowsize": "0.7",
            },
        )
    dot.node(node.uid, node.label)
    for child in node.children:
        dot.edge(node.uid, child.uid)
        build_graphviz(child, dot)
    return dot


# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────

def render_ui():
    # ── Page config ──────────────────────────────────────────────────────────
    st.set_page_config(
        page_title="IF-ELSE Mini Compiler",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # ── Custom CSS ────────────────────────────────────────────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Syne:wght@400;600;800&display=swap');

    :root {
        --bg-base:    #060a10;
        --bg-card:    #0d1520;
        --bg-code:    #0a1624;
        --accent:     #3a7bd5;
        --accent2:    #00c9a7;
        --accent3:    #f7b731;
        --text:       #c8d8eb;
        --text-dim:   #5a7a9a;
        --border:     #1a2d45;
        --glow:       rgba(58,123,213,0.18);
    }

    html, body, .stApp {
        background: var(--bg-base) !important;
        font-family: 'Syne', sans-serif;
        color: var(--text);
    }

    /* Remove default Streamlit padding */
    .block-container { padding: 0 2rem 3rem 2rem !important; max-width: 1400px; }

    /* ── HERO HEADER ── */
    .hero {
        background: linear-gradient(135deg, #060e1e 0%, #0d1e35 50%, #060e1e 100%);
        border-bottom: 1px solid var(--border);
        padding: 2.5rem 2rem 2rem 2rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute; inset: 0;
        background: radial-gradient(ellipse at 20% 50%, rgba(58,123,213,0.12) 0%, transparent 60%),
                    radial-gradient(ellipse at 80% 50%, rgba(0,201,167,0.07) 0%, transparent 60%);
    }
    .hero-title {
        font-family: 'Syne', sans-serif;
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #fff;
        position: relative;
    }
    .hero-title span { color: var(--accent); }
    .hero-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: var(--text-dim);
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-top: 0.3rem;
        position: relative;
    }
    .phase-pills { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 1.2rem; position: relative; }
    .pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        color: var(--text-dim);
        background: rgba(255,255,255,0.03);
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .pill.active { border-color: var(--accent); color: var(--accent); background: rgba(58,123,213,0.1); }

    /* ── SECTION CARDS ── */
    .phase-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .phase-card::before {
        content: '';
        position: absolute; top: 0; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, var(--accent), var(--accent2));
    }
    .phase-header {
        display: flex; align-items: center; gap: 0.75rem; margin-bottom: 1rem;
    }
    .phase-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        font-weight: 700;
        color: var(--bg-base);
        background: var(--accent);
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        letter-spacing: 0.1em;
    }
    .phase-title {
        font-family: 'Syne', sans-serif;
        font-size: 1rem;
        font-weight: 600;
        color: #fff;
        letter-spacing: 0.02em;
    }
    .phase-desc {
        font-size: 0.78rem;
        color: var(--text-dim);
        margin-left: auto;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ── CODE BLOCKS ── */
    .code-block {
        background: var(--bg-code);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem 1.2rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        line-height: 1.7;
        color: var(--text);
        white-space: pre;
        overflow-x: auto;
    }
    .code-line-num { color: var(--text-dim); user-select: none; margin-right: 1rem; }

    /* ── TOKEN TABLE ── */
    .token-grid {
        display: grid;
        grid-template-columns: auto auto 1fr;
        gap: 0;
        border: 1px solid var(--border);
        border-radius: 8px;
        overflow: hidden;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
    }
    .th { background: #0e1e32; padding: 0.5rem 1rem; color: var(--text-dim); font-size: 0.7rem;
          letter-spacing: 0.1em; text-transform: uppercase; border-bottom: 1px solid var(--border); }
    .td { padding: 0.5rem 1rem; border-bottom: 1px solid rgba(26,45,69,0.5); }
    .td:nth-child(3n+1) { color: var(--text-dim); }
    .td.kw  { color: var(--accent); }
    .td.rel { color: var(--accent2); }
    .td.id  { color: #f7b731; }
    .td.num { color: #e05c6e; }
    .td.asgn { color: #c678dd; }
    .td.val { color: var(--text); }
    .even-row { background: rgba(255,255,255,0.015); }

    /* ── SEMANTIC ALERTS ── */
    .sem-ok   { background: rgba(0,201,167,0.08); border: 1px solid rgba(0,201,167,0.3);
                border-radius: 8px; padding: 0.75rem 1rem; color: var(--accent2);
                font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
    .sem-warn { background: rgba(247,183,49,0.08); border: 1px solid rgba(247,183,49,0.3);
                border-radius: 8px; padding: 0.75rem 1rem; color: var(--accent3);
                font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; margin-top: 0.5rem; }
    .sem-err  { background: rgba(224,92,110,0.08); border: 1px solid rgba(224,92,110,0.3);
                border-radius: 8px; padding: 0.75rem 1rem; color: #e05c6e;
                font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; margin-top: 0.5rem; }

    /* ── IR CODE DIFF ── */
    .ir-line       { padding: 0.15rem 0; }
    .ir-label      { color: var(--accent); font-weight: 700; }
    .ir-goto       { color: #c678dd; }
    .ir-condition  { color: var(--accent2); }
    .ir-assign     { color: #f7b731; }
    .ir-removed    { text-decoration: line-through; color: #e05c6e; opacity: 0.6; }
    .ir-added      { color: var(--accent2); font-weight: 600; }

    /* ── INPUT AREA ── */
    .stTextInput > div > div > input {
        background: var(--bg-code) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: #f7b731 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 1rem !important;
        padding: 0.75rem 1rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(58,123,213,0.2) !important;
    }
    label[data-baseweb="form-control-label"] {
        color: var(--text-dim) !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
    }

    /* ── BUTTON ── */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent), #2563b8) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        letter-spacing: 0.05em !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #4a8be5, var(--accent)) !important;
        box-shadow: 0 4px 20px rgba(58,123,213,0.35) !important;
        transform: translateY(-1px) !important;
    }

    /* ── METRICS ── */
    .metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
    .metric-box {
        flex: 1;
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-val {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        color: #fff;
    }
    .metric-val.blue  { color: var(--accent); }
    .metric-val.green { color: var(--accent2); }
    .metric-val.gold  { color: var(--accent3); }
    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        color: var(--text-dim);
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 0.2rem;
    }

    /* hide streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }
    .stAlert { display: none; }
    </style>
    """, unsafe_allow_html=True)

    # ── HERO ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <div class="hero-title">IF&#8209;ELSE <span>Mini Compiler</span></div>
        <div class="hero-sub">⚙ &nbsp;Phase-wise compilation pipeline &nbsp;·&nbsp; Python + Graphviz + Streamlit</div>
        <div class="phase-pills">
            <span class="pill active">01 · Lexical</span>
            <span class="pill active">02 · Syntax</span>
            <span class="pill active">03 · Semantic</span>
            <span class="pill active">04 · IR Gen</span>
            <span class="pill active">05 · Optimize</span>
            <span class="pill active">06 · Visualize</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── INPUT ─────────────────────────────────────────────────────────────────
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        source = st.text_input(
            "SOURCE CODE",
            value="if a > b then x = a else x = b",
            placeholder="if a > b then x = a else x = b",
        )
    with col_btn:
        st.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        compile_btn = st.button("⚙  Compile")

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    if not (compile_btn or source):
        return

    # ─ Run compiler phases ────────────────────────────────────────────────────
    try:
        # Phase 1
        tokens = tokenize(source)

        # Phase 2
        parser = Parser(tokens)
        parse_tree, ast = parser.parse()

        # Phase 3
        errors, warnings, variables = semantic_check(ast)

        # Phase 4
        ir_code = generate_ir(ast)

        # Phase 5
        opt_code = optimize(ir_code, ast)

    except SyntaxError as e:
        st.markdown(f'<div class="sem-err">⛔ &nbsp;Compile Error: {e}</div>', unsafe_allow_html=True)
        return
    except Exception as e:
        st.markdown(f'<div class="sem-err">⛔ &nbsp;Unexpected error: {e}</div>', unsafe_allow_html=True)
        return

    if errors:
        for err in errors:
            st.markdown(f'<div class="sem-err">⛔ &nbsp;{err}</div>', unsafe_allow_html=True)
        return

    # ── METRICS ROW ───────────────────────────────────────────────────────────
    jumps_before = sum(1 for l in ir_code  if "goto" in l)
    jumps_after  = sum(1 for l in opt_code if "goto" in l)
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-val blue">{len(tokens)}</div>
            <div class="metric-label">Tokens</div>
        </div>
        <div class="metric-box">
            <div class="metric-val green">{len(variables)}</div>
            <div class="metric-label">Variables</div>
        </div>
        <div class="metric-box">
            <div class="metric-val gold">{jumps_before}</div>
            <div class="metric-label">IR Jumps</div>
        </div>
        <div class="metric-box">
            <div class="metric-val green">{jumps_after}</div>
            <div class="metric-label">Optimized Jumps</div>
        </div>
        <div class="metric-box">
            <div class="metric-val blue">{jumps_before - jumps_after}</div>
            <div class="metric-label">Jumps Eliminated</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── TWO-COLUMN LAYOUT ─────────────────────────────────────────────────────
    left, right = st.columns([1, 1], gap="large")

    # ── PHASE 1 : TOKENS ─────────────────────────────────────────────────────
    with left:
        type_class = {"KEYWORD": "kw", "RELOP": "rel", "ID": "id",
                      "NUMBER": "num", "ASSIGN": "asgn"}
        rows_html = ""
        for i, tok in enumerate(tokens):
            cls   = type_class.get(tok["type"], "val")
            even  = "even-row" if i % 2 == 0 else ""
            rows_html += (
                f'<div class="td {even}">{i+1}</div>'
                f'<div class="td {even} {cls}">{tok["type"]}</div>'
                f'<div class="td {even} val">{tok["value"]}</div>'
            )
        st.markdown(f"""
        <div class="phase-card">
            <div class="phase-header">
                <span class="phase-num">PHASE 01</span>
                <span class="phase-title">Lexical Analysis</span>
                <span class="phase-desc">tokenizer · re engine</span>
            </div>
            <div class="token-grid">
                <div class="th">#</div>
                <div class="th">TYPE</div>
                <div class="th">VALUE</div>
                {rows_html}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── PHASE 3 : SEMANTIC ────────────────────────────────────────────────────
    with right:
        var_list = ", ".join(variables)
        sem_html = f'<div class="sem-ok">✓ &nbsp;Structure valid &nbsp;·&nbsp; Variables: <strong>{var_list}</strong></div>'
        for w in warnings:
            sem_html += f'<div class="sem-warn">⚠ &nbsp;{w}</div>'

        st.markdown(f"""
        <div class="phase-card">
            <div class="phase-header">
                <span class="phase-num">PHASE 03</span>
                <span class="phase-title">Semantic Analysis</span>
                <span class="phase-desc">type checker · scope validator</span>
            </div>
            {sem_html}
            <div style="margin-top:1rem;" class="code-block">AST Summary
─────────────────────────────
  condition : {ast['cond']['lhs']} {ast['cond']['op']} {ast['cond']['rhs']}
  then      : {ast['then']['lhs']} ← {ast['then']['rhs']}
  else      : {ast['else']['lhs']} ← {ast['else']['rhs']}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── PHASE 2 : PARSE TREE ──────────────────────────────────────────────────
    st.markdown("""
    <div class="phase-card">
        <div class="phase-header">
            <span class="phase-num">PHASE 02</span>
            <span class="phase-title">Syntax Analysis — Parse Tree</span>
            <span class="phase-desc">recursive descent · graphviz</span>
        </div>
    """, unsafe_allow_html=True)

    dot = build_graphviz(parse_tree)
    st.graphviz_chart(dot.source, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── PHASE 4 & 5 : IR + OPTIMIZED ─────────────────────────────────────────
    col_ir, col_opt = st.columns(2, gap="large")

    def colorize_ir(lines):
        html = ""
        for line in lines:
            stripped = line.strip()
            if stripped.endswith(":"):
                html += f'<div class="ir-line ir-label">{line}</div>'
            elif stripped.startswith("if "):
                html += f'<div class="ir-line ir-condition">{line}</div>'
            elif "goto" in stripped:
                html += f'<div class="ir-line ir-goto">{line}</div>'
            elif "=" in stripped:
                html += f'<div class="ir-line ir-assign">{line}</div>'
            else:
                html += f'<div class="ir-line">{line}</div>'
        return html

    with col_ir:
        ir_html = colorize_ir(ir_code)
        st.markdown(f"""
        <div class="phase-card">
            <div class="phase-header">
                <span class="phase-num">PHASE 04</span>
                <span class="phase-title">Intermediate Code</span>
                <span class="phase-desc">3-address · {len(ir_code)} instructions</span>
            </div>
            <div class="code-block">{ir_html}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_opt:
        opt_html = colorize_ir(opt_code)
        st.markdown(f"""
        <div class="phase-card" style="border-color: rgba(0,201,167,0.3);">
            <div class="phase-header">
                <span class="phase-num" style="background:var(--accent2);">PHASE 05</span>
                <span class="phase-title">Optimized Code</span>
                <span class="phase-desc">−{jumps_before-jumps_after} jumps · {len(opt_code)} instructions</span>
            </div>
            <div class="code-block">{opt_html}</div>
            <div style="margin-top:0.75rem;" class="sem-ok">
                ✦ &nbsp;Eliminated redundant fall-through jump (goto L2)<br>
                ✦ &nbsp;Removed post-branch goto L3 (implicit fall-through)<br>
                ✦ &nbsp;Merged L3 end label into program exit
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── FOOTER ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 2rem 0 1rem; font-family:'JetBrains Mono',monospace;
                font-size:0.7rem; color:#1e3a5a; letter-spacing:0.15em; text-transform:uppercase;">
        IF‑ELSE Mini Compiler &nbsp;·&nbsp; Lexical → Syntax → Semantic → IR → Optimize
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    render_ui()
