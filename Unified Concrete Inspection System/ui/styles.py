"""Engineering workstation styling for the concrete inspection application."""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
    :root {
        --ink: #16202b;
        --muted: #64717f;
        --faint: #8a97a5;
        --line: #d8dee5;
        --line-soft: #e6ebf0;
        --paper: #ffffff;
        --canvas: #edf0f3;
        --navy: #132333;
        --navy-2: #1b3145;
        --steel: #2c4a66;
        --red: #b42318;
        --green: #157347;
        --mono: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    .block-container {
        max-width: 1240px;
        padding: 1.35rem 2.1rem 3.5rem;
    }
    h1, h2, h3, h4 { color: var(--ink); letter-spacing: -.01em; }
    p, li { color: #37424e; }
    [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stCaptionContainer"] p { font-size: .76rem; line-height: 1.45; }
    hr { border-color: var(--line); }

    /* ------------------------------------------------------------------ sidebar */
    [data-testid="stSidebar"] {
        background: var(--navy);
        border-right: 1px solid #07121c;
    }
    [data-testid="stSidebar"] > div:first-child { padding: 1.15rem 1rem 2rem; }
    .side-brand {
        display: flex;
        align-items: center;
        gap: .65rem;
        padding-bottom: 1.05rem;
        margin-bottom: 1.05rem;
        border-bottom: 1px solid #23384c;
    }
    .side-mark {
        width: 34px;
        height: 34px;
        border: 1px solid #547490;
        border-radius: 3px;
        background: #0d1a26;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: #dfe9f2;
        font-family: var(--mono);
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .04em;
    }
    .side-brand-copy { display: flex; flex-direction: column; line-height: 1.25; }
    .side-name { color: #f2f6fa; font-size: .88rem; font-weight: 650; }
    .side-sub {
        color: #8ba0b4;
        font-size: .64rem;
        letter-spacing: .06em;
        text-transform: uppercase;
        margin-top: .15rem;
    }
    .side-label {
        color: #7f95a9;
        font-family: var(--mono);
        font-size: .6rem;
        font-weight: 600;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin: 1.25rem 0 .5rem;
    }
    [data-testid="stSidebar"] .stRadio [role="radiogroup"] { gap: .12rem; }
    [data-testid="stSidebar"] .stRadio label {
        padding: .48rem .55rem;
        border: 1px solid transparent;
        border-radius: 3px;
        margin-bottom: .05rem;
        transition: background .12s ease;
    }
    [data-testid="stSidebar"] .stRadio label:hover { background: #1a2d3f; }
    [data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background: var(--navy-2);
        border-color: #2c4862;
    }
    [data-testid="stSidebar"] .stRadio label p {
        color: #c4d2df;
        font-size: .83rem;
    }
    [data-testid="stSidebar"] .stRadio label:has(input:checked) p {
        color: #ffffff;
        font-weight: 600;
    }
    [data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p { margin: 0; }
    [data-testid="stSidebar"] .stRadio input { accent-color: #7fa5c4; }

    .side-flow { display: flex; flex-direction: column; gap: .35rem; }
    .side-step {
        display: flex;
        gap: .55rem;
        align-items: flex-start;
        padding: .45rem .55rem;
        background: #16293b;
        border: 1px solid #20374c;
        border-radius: 3px;
    }
    .side-step > span {
        color: #7d9ab3;
        font-family: var(--mono);
        font-size: .62rem;
        padding-top: .1rem;
    }
    .side-step div { display: flex; flex-direction: column; line-height: 1.3; }
    .side-step strong { color: #d9e4ee; font-size: .76rem; font-weight: 600; }
    .side-step em {
        color: #8499ac;
        font-style: normal;
        font-family: var(--mono);
        font-size: .62rem;
    }
    .side-meta { border-top: 1px solid #22374a; }
    .side-meta div {
        display: flex;
        justify-content: space-between;
        gap: .75rem;
        padding: .38rem 0;
        border-bottom: 1px solid #1b2e40;
    }
    .side-meta span { color: #8499ac; font-size: .68rem; }
    .side-meta strong {
        color: #cddae6;
        font-family: var(--mono);
        font-size: .64rem;
        font-weight: 500;
        text-align: right;
    }

    /* ------------------------------------------------------------------ header */
    .app-header {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1.5rem;
        background: var(--paper);
        border: 1px solid var(--line);
        border-top: 3px solid var(--steel);
        border-radius: 3px;
        padding: .95rem 1.15rem .9rem;
        margin-bottom: 1.5rem;
    }
    .app-eyebrow {
        color: var(--muted);
        font-family: var(--mono);
        font-size: .6rem;
        font-weight: 600;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: .3rem;
    }
    .app-eyebrow span { color: #9aa8b6; padding: 0 .25rem; }
    .app-header h1 {
        font-size: 1.5rem;
        font-weight: 640;
        line-height: 1.15;
        margin: 0;
    }
    .app-header-right {
        display: flex;
        flex-direction: column;
        align-items: flex-end;
        gap: .35rem;
    }
    .app-id {
        color: var(--faint);
        font-family: var(--mono);
        font-size: .63rem;
        letter-spacing: .06em;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: .38rem;
        color: #40505f;
        background: #f3f6f8;
        border: 1px solid var(--line);
        border-radius: 2px;
        padding: .22rem .5rem;
        font-size: .68rem;
        white-space: nowrap;
    }
    .status-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--green);
        box-shadow: 0 0 0 2px #dcefe4;
    }

    /* ------------------------------------------------------------------ sections */
    .section-head {
        display: flex;
        align-items: flex-start;
        gap: .65rem;
        border-bottom: 1px solid var(--line);
        padding-bottom: .45rem;
        margin: 1.6rem 0 .8rem;
    }
    .section-head:first-of-type { margin-top: .2rem; }
    .section-index {
        color: var(--steel);
        background: #e4eaf0;
        border: 1px solid #d2dbe4;
        border-radius: 2px;
        font-family: var(--mono);
        font-size: .6rem;
        font-weight: 600;
        line-height: 1;
        padding: .28rem .34rem;
        margin-top: .15rem;
    }
    .section-title { display: flex; flex-direction: column; gap: .1rem; }
    .section-title h2 {
        font-size: 1rem;
        font-weight: 650;
        line-height: 1.2;
        margin: 0;
    }
    .section-note { color: var(--muted); font-size: .72rem; line-height: 1.35; }

    .panel-label {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: .75rem;
        border-bottom: 1px solid var(--line-soft);
        padding-bottom: .38rem;
        margin-bottom: .7rem;
    }
    .panel-label > span:first-child {
        color: #33414f;
        font-family: var(--mono);
        font-size: .66rem;
        font-weight: 600;
        letter-spacing: .07em;
        text-transform: uppercase;
    }
    .panel-label-meta {
        color: var(--faint);
        font-size: .66rem;
        text-align: right;
    }

    .meta-panel {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 3px;
        overflow: hidden;
    }
    .meta-cell {
        padding: .55rem .7rem;
        border-right: 1px solid var(--line-soft);
    }
    .meta-cell:last-child { border-right: 0; }
    .meta-key {
        color: var(--faint);
        font-family: var(--mono);
        font-size: .58rem;
        letter-spacing: .08em;
        text-transform: uppercase;
        margin-bottom: .16rem;
    }
    .meta-value {
        color: #26323e;
        font-size: .77rem;
        font-weight: 550;
        line-height: 1.3;
        word-break: break-word;
    }

    /* ------------------------------------------------------------------ controls */
    [data-testid="stFileUploader"] {
        background: var(--paper);
        border: 1px dashed #c3ced9;
        border-radius: 3px;
        padding: .35rem .55rem;
    }
    [data-testid="stFileUploader"] section { padding: .7rem; }
    [data-testid="stFileUploader"] small { color: var(--muted); }
    [data-testid="stFileUploader"]:hover { border-color: #93a8ba; }

    div.stButton > button[kind="primary"] {
        background: var(--navy);
        border: 1px solid var(--navy);
        border-radius: 3px;
        color: #ffffff;
        font-size: .82rem;
        font-weight: 600;
        padding: .44rem 1rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #1d3850;
        border-color: #1d3850;
        color: #ffffff;
    }
    div.stButton > button:not([kind="primary"]) {
        border: 1px solid var(--line);
        border-radius: 3px;
        background: #ffffff;
        color: #33414f;
    }
    div.stDownloadButton > button {
        background: #ffffff;
        border: 1px solid #c9d4de;
        border-radius: 3px;
        color: #26323e;
        font-size: .75rem;
        font-weight: 550;
    }
    div.stDownloadButton > button:hover {
        border-color: var(--steel);
        color: var(--steel);
    }
    [data-testid="stExpander"] {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 3px;
        margin-top: .6rem;
    }
    [data-testid="stExpander"] summary { font-size: .8rem; color: #33414f; }
    .stAlert { border-radius: 3px; }
    [data-testid="stSelectbox"] label p {
        color: #33414f;
        font-size: .79rem;
        font-weight: 600;
    }
    [data-baseweb="select"] > div {
        border-radius: 3px;
        border-color: #c9d4de;
        background: #ffffff;
        font-size: .82rem;
        min-height: 38px;
    }

    /* ------------------------------------------------------------------ workspace */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: transparent;
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-radius: 3px;
    }
    .stProgress > div > div > div { background-color: var(--steel); }
    .stProgress > div > div { background-color: #dfe6ec; }

    [data-testid="stImage"] img {
        border: 1px solid var(--line);
        border-radius: 2px;
        background: #f8fafb;
    }
    [data-testid="stImage"] figcaption { color: var(--muted); font-size: .72rem; }
    [data-testid="stVideo"] { max-width: 100%; }
    [data-testid="stVideo"] video {
        border: 1px solid var(--line);
        border-radius: 2px;
        background: #0b131a;
        width: 100%;
    }

    /* ------------------------------------------------------------------ result */
    .result-panel {
        background: var(--paper);
        border: 1px solid var(--line);
        border-left: 4px solid var(--line);
        border-radius: 2px;
        padding: .85rem 1rem;
        margin: 0 0 .7rem;
    }
    .result-panel.defect { background: #fdf8f7; border-left-color: var(--red); }
    .result-panel.normal { background: #f6fbf8; border-left-color: var(--green); }
    .result-panel.error { background: #fafafa; border-left-color: #6b7280; }
    .result-kicker {
        color: var(--faint);
        font-family: var(--mono);
        font-size: .58rem;
        font-weight: 600;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .result-title {
        color: var(--ink);
        font-size: 1.2rem;
        font-weight: 650;
        line-height: 1.25;
        margin: .16rem 0 .12rem;
    }
    .result-panel.defect .result-title { color: var(--red); }
    .result-panel.normal .result-title { color: var(--green); }
    .result-meta {
        color: #43505d;
        font-size: .75rem;
        font-variant-numeric: tabular-nums;
        margin-bottom: .1rem;
    }
    .result-meta strong { color: var(--ink); font-weight: 650; }
    .result-copy { color: var(--muted); font-size: .78rem; margin-top: .2rem; }

    /* ------------------------------------------------------------------ metrics */
    div[data-testid="stMetric"] {
        background: var(--paper);
        border: 1px solid var(--line);
        border-top: 2px solid var(--steel);
        border-radius: 2px;
        padding: .55rem .7rem .5rem;
        min-height: 74px;
    }
    div[data-testid="stMetricLabel"] p {
        color: var(--faint);
        font-family: var(--mono);
        font-size: .58rem;
        letter-spacing: .06em;
        text-transform: uppercase;
    }
    div[data-testid="stMetricValue"] {
        color: #1c2834;
        font-size: 1.16rem;
        font-weight: 620;
        font-variant-numeric: tabular-nums;
    }

    /* ------------------------------------------------------------------ scores */
    .scores-panel {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 3px;
        padding: .55rem .8rem .7rem;
    }
    .score-row { margin: .52rem 0; }
    .score-row:last-child { margin-bottom: .1rem; }
    .score-label {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        color: #37424e;
        font-size: .76rem;
        margin-bottom: .2rem;
    }
    .score-value {
        font-family: var(--mono);
        font-size: .71rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }
    .score-track {
        height: 6px;
        background: #edf1f4;
        border-radius: 1px;
        overflow: hidden;
    }
    .score-fill { height: 6px; }

    /* ------------------------------------------------------------------ distributions */
    .dist-panel {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 3px;
        padding: .55rem .8rem .65rem;
    }
    .dist-row {
        display: flex;
        align-items: center;
        gap: .6rem;
        margin: .42rem 0;
    }
    .dist-name {
        width: 118px;
        color: #37424e;
        font-size: .74rem;
        font-weight: 600;
    }
    .dist-track {
        flex: 1;
        height: 6px;
        background: #edf1f4;
        border-radius: 1px;
        overflow: hidden;
    }
    .dist-fill { height: 6px; }
    .dist-count {
        width: 32px;
        color: #26323e;
        font-family: var(--mono);
        font-size: .68rem;
        text-align: right;
        font-variant-numeric: tabular-nums;
    }
    .dist-share {
        width: 34px;
        color: var(--faint);
        font-family: var(--mono);
        font-size: .62rem;
        text-align: right;
    }

    /* ------------------------------------------------------------------ timeline */
    .timeline {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 3px;
        padding: .7rem .8rem .65rem;
    }
    .timeline-head {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        color: var(--faint);
        font-family: var(--mono);
        font-size: .6rem;
        letter-spacing: .05em;
        text-transform: uppercase;
        margin-bottom: .5rem;
    }
    .timeline-track {
        position: relative;
        height: 42px;
        background: #f4f7f9;
        border: 1px solid #e1e8ee;
        border-radius: 1px;
        overflow: hidden;
    }
    .tl-mark {
        position: absolute;
        top: 0;
        bottom: 0;
        width: 2px;
        margin-left: -1px;
        opacity: .85;
    }
    .tl-mark.crack { background: var(--red); opacity: 1; }
    .tl-mark.defect { background: #c47064; }
    .tl-mark.normal { background: #4b8f70; }
    .timeline-axis {
        display: flex;
        justify-content: space-between;
        color: var(--faint);
        font-family: var(--mono);
        font-size: .6rem;
        margin-top: .25rem;
    }
    .timeline-legend {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: .85rem;
        color: var(--muted);
        font-size: .66rem;
        margin-top: .45rem;
        padding-top: .4rem;
        border-top: 1px solid var(--line-soft);
    }
    .timeline-legend > span { display: inline-flex; align-items: center; gap: .3rem; }
    .timeline-legend .lg { width: 8px; height: 8px; display: inline-block; }
    .lg.crack { background: var(--red); }
    .lg.defect { background: #c47064; }
    .lg.normal { background: #4b8f70; }
    .timeline-legend .tl-note {
        color: var(--faint);
        font-family: var(--mono);
        font-size: .6rem;
        margin-left: auto;
    }

    /* ------------------------------------------------------------------ data / tabs */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 2px;
        overflow: hidden;
    }
    [data-baseweb="tab-list"] {
        gap: .15rem;
        border-bottom: 1px solid var(--line);
    }
    [data-baseweb="tab"] {
        font-size: .77rem;
        font-weight: 550;
        color: var(--muted);
        padding-left: .7rem;
        padding-right: .7rem;
    }
    [data-baseweb="tab"][aria-selected="true"] { color: var(--navy); }
    [data-baseweb="tab-highlight"] { background-color: var(--steel); }
    [data-baseweb="tab-border"] { background-color: var(--line); }

    @media (max-width: 900px) {
        .block-container { padding: 1rem 1rem 2.5rem; }
        .app-header { flex-direction: column; align-items: flex-start; gap: .7rem; }
        .app-header-right { flex-direction: row; align-items: center; }
        .app-header h1 { font-size: 1.32rem; }
        .dist-name { width: 96px; }
        .timeline-legend .tl-note { margin-left: 0; }
    }
</style>
"""


def apply_styles() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
