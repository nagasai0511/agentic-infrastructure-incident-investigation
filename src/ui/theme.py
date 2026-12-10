"""Static styling and artwork for the Streamlit dashboard.

Everything in this module is a trusted constant rendered with
``unsafe_allow_html``. Never interpolate cluster, user or model text into it;
escape dynamic values with ``html.escape`` where they are rendered.
"""

_HEPTAGON = "50,4 86,21.3 94.8,60.2 70,91.4 30,91.4 5.2,60.2 14,21.3"
_SPOKES = (
    "M50 36L50 20M60.9 41.3L73.5 31.3M63.6 53.1L79.2 56.7M56.1 62.6L63 77"
    "M43.9 62.6L37 77M36.4 53.1L20.8 56.7M39.1 41.3L26.5 31.3"
)


def _wheel_svg(css_class: str) -> str:
    """Return an original ship's-wheel mark used as the application logo."""
    return (
        f'<svg class="{css_class}" viewBox="0 0 100 100" role="img" '
        'aria-label="Kubernetes incident investigator logo" '
        'xmlns="http://www.w3.org/2000/svg">'
        f'<polygon points="{_HEPTAGON}" fill="#0070F8" stroke="#00DBE4" '
        'stroke-width="3" stroke-linejoin="round"/>'
        '<circle cx="50" cy="50" r="24" fill="none" stroke="#ffffff" '
        'stroke-width="5"/>'
        '<circle cx="50" cy="50" r="6" fill="#ffffff"/>'
        f'<path d="{_SPOKES}" stroke="#ffffff" stroke-width="5" '
        'stroke-linecap="round" fill="none"/>'
        "</svg>"
    )


SIDEBAR_BRAND_HTML = (
    '<div class="brand">'
    f"{_wheel_svg('brand-logo')}"
    '<div class="brand-title">Agentic<br>Infrastructure<br>'
    "Incident Investigator</div>"
    "</div>"
)

SIDEBAR_CLOCK_ICON_HTML = (
    '<svg class="sidebar-clock" viewBox="0 0 24 24" aria-hidden="true" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" '
    'stroke-width="2"/>'
    '<path d="M12 7v5l3 2" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

HEADER_ICON_HTML = (
    '<svg class="header-icon" viewBox="0 0 100 110" role="img" '
    'aria-label="Incident investigation" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="shield" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#0070F8"/><stop offset="1" stop-color="#7764FC"/>'
    "</linearGradient></defs>"
    '<path d="M50 4L90 18V52C90 78 72 96 50 106C28 96 10 78 10 52V18Z" '
    'fill="url(#shield)" stroke="#B1B9BE" stroke-width="3" '
    'stroke-linejoin="round"/>'
    '<circle cx="46" cy="48" r="17" fill="#292D3A" stroke="#ffffff" '
    'stroke-width="6"/>'
    '<path d="M59 61L74 76" stroke="#ffffff" stroke-width="8" '
    'stroke-linecap="round"/>'
    "</svg>"
)

CONNECTION_ICON_HTML = _wheel_svg("status-logo")

DASHBOARD_CSS = """
<style>
:root {
    --bg: #292D3A;
    --sidebar-bg: #535C66;
    --card-bg: #353A46;
    --card-border: #535C66;
    --text: #B1B9BE;
    --sidebar-text: #FFFFFF;
    --muted: rgba(177, 185, 190, 0.72);
    --blue: #0070F8;
    --green: #01A982;
    --purple: #7764FC;
    --cyan: #00DBE4;
    --error: #873492;
    --pink: #CC54A4;
    --warning: #CC54A4;
}
.stApp { background: var(--bg); color: var(--text); }
header[data-testid="stHeader"] { background: transparent; }
.stAppDeployButton { display: none; }
.block-container {
    padding: 2.2rem 2rem 3rem 2rem;
    max-width: 1200px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--sidebar-bg);
    border-right: 2px solid var(--purple);
}
section[data-testid="stSidebar"][data-collapsed="false"] {
    width: 250px !important;
    min-width: 250px !important;
}
section[data-testid="stSidebar"] code {
    background: var(--bg);
    color: var(--text);
    font-size: 0.75rem;
    word-break: break-all;
}
.brand { padding: 0.4rem 0 1.1rem 0.2rem; }
.brand-logo { width: 64px; height: 64px; display: block; margin-bottom: 0.8rem; }
.brand-title { font-size: 1.2rem; font-weight: 700; line-height: 1.25; }
.st-key-new_investigation button {
    width: 100%;
    background: var(--blue);
    border: none;
    color: #fff;
    font-weight: 600;
    padding: 0.55rem 0.8rem;
    border-radius: 8px;
    justify-content: flex-start;
}
.st-key-new_investigation button:hover { background: var(--purple); }
.sidebar-heading {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-weight: 600;
    margin: 1.6rem 0 0.5rem 0;
}
.sidebar-clock { width: 18px; height: 18px; color: var(--cyan); }
.activity-item {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.65rem 0.8rem;
    margin-bottom: 0.4rem;
    border-radius: 8px;
    background: rgba(41, 45, 58, 0.55);
}
.activity-label { font-weight: 600; font-size: 0.92rem; }
.activity-time { color: var(--muted); font-size: 0.78rem; }
section[data-testid="stSidebar"] .activity-time { color: var(--sidebar-text); }
.dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex: 0 0 10px;
    display: inline-block;
    background: var(--muted);
}
.dot-incident { background: var(--pink); }
.dot-operational { background: var(--cyan); }
.dot-connected { background: var(--green); }
.dot-unavailable { background: var(--error); }
.dot-unknown { background: var(--muted); }
.evidence-ratio {
    --tone: var(--muted);
    display: flex;
    align-items: center;
    color: var(--tone);
    font-weight: 600;
    margin: 0.2rem 0 0.8rem 0;
}
.evidence-ratio::before {
    content: "\\2713";
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.25rem;
    height: 1.25rem;
    margin-right: 0.6rem;
    border-radius: 50%;
    background: var(--tone);
    color: #05150b;
    font-size: 0.8rem;
}
.evidence-ratio-all { --tone: var(--green); }
.evidence-ratio-partial { --tone: var(--warning); }
.evidence-ratio-partial::before { content: "!"; }
.evidence-ratio-none { --tone: var(--error); }
.evidence-ratio-none::before { content: "\\2715"; }
section[data-testid="stSidebar"] div[data-testid="stExpander"] details {
    background: transparent;
    border: none;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {
    padding-left: 0;
    font-weight: 600;
}

/* Header and connection status */
.connection-status {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 0.6rem;
    font-size: 0.85rem;
    margin-bottom: 0.4rem;
}
.status-logo { width: 22px; height: 22px; }
.header-icon { width: 64px; height: 72px; display: block; }
div[data-testid="stHeading"] h1 {
    font-size: 2.1rem !important;
    font-weight: 600 !important;
    letter-spacing: 0;
    padding: 0;
    color: var(--cyan) !important;
}
.header-spacer { height: 2.9rem; }

/* Request card */
div[data-testid="stForm"] {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-left: 4px solid var(--purple);
    border-radius: 14px;
    padding: 0.9rem 1rem;
}
div[data-testid="stForm"] textarea {
    background: transparent;
    border: none;
    font-size: 1.05rem;
    line-height: 1.5;
}
div[data-testid="stForm"] div[data-testid="stTextAreaRootElement"] {
    background: rgba(41, 45, 58, 0.55);
    border: 1px solid var(--card-border);
    border-radius: 8px;
}
div[data-testid="stForm"] div[data-testid="stTextAreaRootElement"]:focus-within {
    border-color: var(--purple);
}
div[data-testid="stFormSubmitButton"] button {
    width: 100%;
    background: var(--blue);
    border: none;
    color: #fff;
    font-weight: 600;
    padding: 0.7rem 1rem;
    border-radius: 10px;
    white-space: nowrap;
    box-shadow: 0 0 18px rgba(0, 112, 248, 0.45);
}
div[data-testid="stFormSubmitButton"] button p { white-space: nowrap; overflow: visible; }

/* Result banner */
.st-key-banner_complete {
    border: 1px solid rgba(1, 169, 130, 0.65);
    border-radius: 10px;
    background: linear-gradient(90deg, rgba(1, 169, 130, 0.14), rgba(1, 169, 130, 0.03));
    padding: 0.45rem 0.9rem;
}
.st-key-banner_complete div[data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-banner_complete div[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.st-key-banner_complete p { font-size: 1.1rem; margin: 0 !important; }
.banner-confidence { text-align: right; font-weight: 600; white-space: nowrap; line-height: 1.8; }
.pill {
    display: inline-block;
    padding: 0.12rem 0.9rem;
    border-radius: 999px;
    font-weight: 600;
    margin-left: 0.4rem;
}
.pill-high, .pill-medium { background: var(--green); color: #fff; }
.pill-low { background: var(--warning); color: #fff; }
.pill-insufficient { background: var(--error); color: #fff; }

/* Report cards */
div[class*="st-key-card_"], div[class*="st-key-banner_"] {
    border: 1px solid var(--card-border);
    border-radius: 12px;
    background: var(--card-bg);
}
div[class*="st-key-card_"] { gap: 0.5rem; padding: 0.6rem 0.9rem; }
div[class*="st-key-card_"] h2,
div[class*="st-key-card_"] h3 { padding-top: 0.2rem; }
div[class*="st-key-card_"] h2 { font-size: 1.45rem !important; font-weight: 600; }
div[class*="st-key-card_"] h3 { font-size: 1.1rem; }
div[class*="st-key-card_"] div[data-testid="stCaptionContainer"] {
    font-size: 0.75rem;
    line-height: 1.35;
}
div[data-testid="stText"] {
    font-family: inherit;
    white-space: pre-wrap;
}
div[data-testid="stText"] p, div[data-testid="stText"] {
    font-size: 0.95rem;
}

/* Cards in one row share the height of the tallest card. */
div[data-testid="stHorizontalBlock"] { align-items: stretch; }
div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] { flex: 1 1 auto; }
div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"] {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}
div[data-testid="stColumn"] div[class*="st-key-card_"] { flex: 1 1 auto; }

.kv { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
.kv th {
    text-align: left;
    font-weight: 400;
    color: var(--muted);
    padding: 0.15rem 0.8rem 0.15rem 0;
    width: 5.2rem;
    border: none;
    vertical-align: top;
}
.kv td { padding: 0.15rem 0; border: none; overflow-wrap: anywhere; }

/* Expanders */
div[data-testid="stExpander"] details {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 12px;
}
div[data-testid="stExpander"] summary { padding: 0.7rem 1rem; font-size: 1rem; }
</style>
"""
