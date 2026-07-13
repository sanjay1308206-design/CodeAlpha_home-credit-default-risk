"""
utils/helper.py
================

Responsible exclusively for:
    - Formatting primitives (currency, percentages, compact numbers).
    - Mapping a risk tier label to its color/icon (single source of
      truth so every page's badge, card, and chart agrees visually).
    - Building small, reusable HTML snippets (metric cards, risk badges,
      progress bars, alerts, section dividers, the hero banner) that
      pages render via `st.markdown(html, unsafe_allow_html=True)`.
    - Injecting the project's `assets/styles.css` stylesheet once per
      page load.

Every HTML-returning function here is a pure string builder: given
plain Python values in, plain HTML string out. This keeps them trivially
unit-testable (no Streamlit runtime required) and keeps `pages/*.py`
free of raw HTML literals scattered across the codebase - a page simply
calls `st.markdown(render_metric_card(...), unsafe_allow_html=True)`.

Only `inject_custom_css` touches the Streamlit API directly, since
injecting a stylesheet is inherently a Streamlit-runtime action.

Usage:
    from utils.helper import (
        format_currency,
        get_risk_color,
        render_metric_card,
        render_risk_badge,
        inject_custom_css,
    )

    inject_custom_css()
    st.markdown(render_metric_card("Applicants Scored", "12,480", icon="📊"), unsafe_allow_html=True)
"""

from __future__ import annotations

import logging
from html import escape
from pathlib import Path

import streamlit as st

from config import AppConfig, Colors

logger = logging.getLogger(__name__)

#: Ordered risk tiers, from lowest to highest severity, used to validate
#: and iterate over tiers consistently across formatting and rendering.
_risk_tierS: tuple[str, ...] = ("Low Risk", "Medium Risk", "High Risk", "Very High Risk")

#: Maps each risk tier label to its color (kept aligned with
#: `config.Colors.CHART_RISK`, which is ordered [low, medium, high,
#: very high]) and a representative icon glyph.
_RISK_STYLE: dict[str, dict[str, str]] = {
    "Low Risk": {"color": Colors.CHART_RISK[0], "icon": "✅"},
    "Medium Risk": {"color": Colors.CHART_RISK[1], "icon": "⚠️"},
    "High Risk": {"color": Colors.CHART_RISK[2], "icon": "🔶"},
    "Very High Risk": {"color": Colors.CHART_RISK[3], "icon": "⛔"},
}

#: Maps a generic alert type to its accent color and icon, for
#: `render_alert`.
_ALERT_STYLE: dict[str, dict[str, str]] = {
    "info": {"color": Colors.INFO, "icon": "ℹ️"},
    "success": {"color": Colors.SUCCESS, "icon": "✅"},
    "warning": {"color": Colors.WARNING, "icon": "⚠️"},
    "danger": {"color": Colors.DANGER, "icon": "⛔"},
}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def format_currency(value: float, *, currency_symbol: str = "$", decimals: int = 0) -> str:
    """
    Format a numeric value as a currency string with thousands
    separators.

    Args:
        value: The numeric amount to format.
        currency_symbol: Symbol prefixed to the formatted amount.
        decimals: Number of decimal places to display.

    Returns:
        A formatted string, e.g. `format_currency(125000)` -> `"$125,000"`.
    """
    return f"{currency_symbol}{value:,.{decimals}f}"


def format_percentage(value: float, *, decimals: int = 1, already_fraction: bool = True) -> str:
    """
    Format a numeric value as a percentage string.

    Args:
        value: The value to format. If `already_fraction` is True, this
            is expected in [0.0, 1.0] (e.g. a model probability). If
            False, it is treated as already being on a 0-100 scale.
        decimals: Number of decimal places to display.
        already_fraction: Whether `value` needs to be multiplied by 100.

    Returns:
        A formatted string, e.g. `format_percentage(0.4567)` ->
        `"45.7%"`.
    """
    scaled = value * 100 if already_fraction else value
    return f"{scaled:.{decimals}f}%"


def format_compact_number(value: float, *, decimals: int = 1) -> str:
    """
    Format a large number using K/M/B suffixes for compact display in
    metric cards.

    Args:
        value: The numeric value to format.
        decimals: Number of decimal places to display for the scaled
            value.

    Returns:
        A compact formatted string, e.g. `format_compact_number(1250000)`
        -> `"1.3M"`. Values under 1,000 are returned as a plain integer
        string.
    """
    abs_value = abs(value)
    sign = "-" if value < 0 else ""

    if abs_value >= 1_000_000_000:
        return f"{sign}{abs_value / 1_000_000_000:.{decimals}f}B"
    if abs_value >= 1_000_000:
        return f"{sign}{abs_value / 1_000_000:.{decimals}f}M"
    if abs_value >= 1_000:
        return f"{sign}{abs_value / 1_000:.{decimals}f}K"
    return f"{sign}{abs_value:.0f}"


# ---------------------------------------------------------------------------
# Risk label helpers
# ---------------------------------------------------------------------------


def get_risk_color(risk_tier: str) -> str:
    """
    Return the hex color associated with a risk tier label.

    Args:
        risk_tier: One of "Low Risk", "Medium Risk", "High Risk",
            "Very High Risk" (see `config.RiskLabels`).

    Returns:
        A hex color string. Falls back to `Colors.TEXT_SECONDARY` (a
        neutral gray) for an unrecognized tier, so a typo or future new
        tier degrades gracefully instead of raising in the UI.
    """
    style = _RISK_STYLE.get(risk_tier)
    if style is None:
        logger.warning("Unrecognized risk tier '%s'; using neutral color.", risk_tier)
        return Colors.TEXT_SECONDARY
    return style["color"]


def get_risk_icon(risk_tier: str) -> str:
    """
    Return the icon glyph associated with a risk tier label.

    Args:
        risk_tier: One of "Low Risk", "Medium Risk", "High Risk",
            "Very High Risk".

    Returns:
        An emoji glyph. Falls back to a neutral bullet for an
        unrecognized tier.
    """
    style = _RISK_STYLE.get(risk_tier)
    if style is None:
        return "•"
    return style["icon"]


# ---------------------------------------------------------------------------
# HTML component builders
# ---------------------------------------------------------------------------


def render_metric_card(
    label: str,
    value: str,
    *,
    icon: str = "📊",
    delta: str | None = None,
    delta_positive: bool = True,
) -> str:
    """
    Build a glassmorphic metric card: an icon, a large value, a label,
    and an optional delta indicator.

    Args:
        label: Small caption describing the metric (e.g. "Total
            Applicants").
        value: The main, large-display value (e.g. "12,480").
        icon: Emoji or glyph shown at the top of the card.
        delta: Optional change indicator text (e.g. "+4.2% vs last
            month"). Omitted from the card if None.
        delta_positive: Whether `delta` represents a positive/good change
            (colored with `Colors.SUCCESS`) or a negative one (colored
            with `Colors.DANGER`).

    Returns:
        An HTML string for the metric card.
    """
    delta_html = ""
    if delta is not None:
        delta_color = Colors.SUCCESS if delta_positive else Colors.DANGER
        arrow = "▲" if delta_positive else "▼"
        delta_html = (
            f'<div class="metric-card-delta" style="color:{delta_color};">'
            f"{arrow} {escape(delta)}</div>"
        )

    return f"""
<div class="metric-card">
    <div class="metric-card-icon">{escape(icon)}</div>
    <div class="metric-card-value">{escape(value)}</div>
    <div class="metric-card-label">{escape(label)}</div>
    {delta_html}
</div>
""".strip()


def render_risk_badge(risk_tier: str) -> str:
    """
    Build a colored status badge for a risk tier.

    Args:
        risk_tier: One of "Low Risk", "Medium Risk", "High Risk",
            "Very High Risk".

    Returns:
        An HTML string for a pill-shaped, color-coded badge.
    """
    color = get_risk_color(risk_tier)
    icon = get_risk_icon(risk_tier)
    return (
        f'<span class="risk-badge" style="background-color:{color}22; '
        f'color:{color}; border:1px solid {color}55;">'
        f"{icon} {escape(risk_tier)}</span>"
    )


def render_status_badge(text: str, *, positive: bool = True) -> str:
    """
    Build a generic two-state (positive/negative) status badge, for
    things like "Approve"/"Decline" decisions.

    Args:
        text: The label text shown inside the badge.
        positive: Whether this represents a positive/good status
            (colored with `Colors.SUCCESS`) or negative
            (colored with `Colors.DANGER`).

    Returns:
        An HTML string for a pill-shaped, color-coded badge.
    """
    color = Colors.SUCCESS if positive else Colors.DANGER
    return (
        f'<span class="status-badge" style="background-color:{color}22; '
        f'color:{color}; border:1px solid {color}55;">{escape(text)}</span>'
    )


def render_progress_bar(
    value: float,
    *,
    max_value: float = 100.0,
    color: str | None = None,
    show_label: bool = True,
) -> str:
    """
    Build a horizontal progress bar, used for probability displays and
    feature importance rows.

    Args:
        value: The current value to display.
        max_value: The value representing a full (100%) bar.
        color: Hex color for the filled portion. Defaults to
            `Colors.PRIMARY` if not provided.
        show_label: Whether to show the numeric percentage label above
            the bar.

    Returns:
        An HTML string for the progress bar.

    Raises:
        ValueError: If `max_value` is not positive.
    """
    if max_value <= 0:
        raise ValueError(f"max_value must be positive, got {max_value!r}")

    fill_color = color or Colors.PRIMARY
    percentage = max(0.0, min(100.0, (value / max_value) * 100))
    label_html = (
        f'<div class="progress-bar-label">{percentage:.1f}%</div>'
        if show_label
        else ""
    )

    return f"""
<div class="progress-bar-wrapper">
    {label_html}
    <div class="progress-bar-track">
        <div class="progress-bar-fill" style="width:{percentage:.2f}%; background:{fill_color};"></div>
    </div>
</div>
""".strip()


def render_alert(message: str, *, alert_type: str = "info", title: str | None = None) -> str:
    """
    Build a colored alert/callout box.

    Args:
        message: The body text of the alert.
        alert_type: One of "info", "success", "warning", "danger".
        title: Optional bold title shown above the message.

    Returns:
        An HTML string for the alert box. Falls back to the "info"
        style for an unrecognized `alert_type`.
    """
    style = _ALERT_STYLE.get(alert_type, _ALERT_STYLE["info"])
    title_html = (
        f'<div class="alert-title">{escape(title)}</div>' if title else ""
    )

    return f"""
<div class="alert-box" style="border-left: 4px solid {style['color']}; background:{style['color']}14;">
    <span class="alert-icon">{style['icon']}</span>
    <div class="alert-content">
        {title_html}
        <div class="alert-message">{escape(message)}</div>
    </div>
</div>
""".strip()


def render_section_divider(title: str | None = None) -> str:
    """
    Build a horizontal section divider, optionally with a title label.

    Args:
        title: Optional section title. If omitted, renders a plain
            hairline divider.

    Returns:
        An HTML string for the divider.
    """
    if title:
        return f"""
<div class="section-divider">
    <span class="section-divider-title">{escape(title)}</span>
    <div class="section-divider-line"></div>
</div>
""".strip()
    return '<div class="section-divider-line-only"></div>'


def render_hero_banner(
    title: str = AppConfig.APP_NAME,
    subtitle: str = AppConfig.APP_TAGLINE,
    *,
    icon: str = AppConfig.APP_ICON,
) -> str:
    """
    Build the top-of-page hero banner used on the Dashboard page.

    Args:
        title: Main hero heading. Defaults to the app name.
        subtitle: Supporting subheading. Defaults to the app tagline.
        icon: Icon/emoji shown alongside the title.

    Returns:
        An HTML string for the hero banner section.
    """
    return f"""
<div class="hero-banner">
    <div class="hero-icon">{escape(icon)}</div>
    <h1 class="hero-title">{escape(title)}</h1>
    <p class="hero-subtitle">{escape(subtitle)}</p>
</div>
""".strip()


# ---------------------------------------------------------------------------
# CSS injection (the one Streamlit-runtime touchpoint in this module)
# ---------------------------------------------------------------------------


def inject_custom_css(css_path: Path = AppConfig.STYLES_CSS_PATH) -> None:
    """
    Read and inject the project's custom stylesheet into the current
    Streamlit page.

    Intended to be called once near the top of every page (`app.py` and
    each file in `pages/`), before any `render_*` HTML components are
    displayed, so the classes those components reference (e.g.
    `.metric-card`, `.risk-badge`) are styled.

    Args:
        css_path: Path to the CSS file to inject. Defaults to
            `AppConfig.STYLES_CSS_PATH`.

    Raises:
        FileNotFoundError: If the stylesheet does not exist at
            `css_path`. Raised rather than silently skipped, since a
            missing stylesheet would render every page unstyled without
            any indication why.
    """
    if not css_path.exists():
        message = (
            f"Stylesheet not found at '{css_path}'. Ensure "
            f"assets/styles.css exists before rendering any page."
        )
        logger.error(message)
        raise FileNotFoundError(message)

    css_text = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)