"""
config.py
=========

Central configuration module for the Home Credit Default Risk application.

This module is the single source of truth for:
    - Filesystem paths (models, datasets, assets)
    - Application-wide constants (thresholds, labels, feature groups)
    - The design-token color palette (shared between HTML/CSS components
      and Plotly chart theming, so visuals stay consistent everywhere)
    - Streamlit page configuration

No business logic, data loading, or UI rendering lives here. Every other
module in the project (utils/*, pages/*, app.py) imports from this file
rather than hard-coding paths, colors, or thresholds, so a single edit here
propagates everywhere.

Usage:
    from config import (
        AppConfig,
        Colors,
        RiskThresholds,
        FEATURE_GROUPS,
    )

    model_path = AppConfig.MODEL_PATH
    primary_color = Colors.PRIMARY
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Final


# ---------------------------------------------------------------------------
# Base directory resolution
# ---------------------------------------------------------------------------

#: Absolute path to the project root (the directory containing this file).
#: Resolving this dynamically (instead of hard-coding an OS-specific path)
#: keeps the project portable across local dev, CI, and cloud deployment
#: (e.g. Streamlit Community Cloud, Docker containers, internal servers).
BASE_DIR: Final[Path] = Path(__file__).resolve().parent


@dataclass(frozen=True)
class AppConfig:
    """
    Application-wide configuration: paths, metadata, and runtime settings.

    Attributes:
        APP_NAME: Display name of the application, used in the page title
            and hero banner.
        APP_TAGLINE: Short subtitle shown under the app name in the sidebar
            and hero section.
        APP_ICON: Emoji or path used as the browser tab icon.
        VERSION: Semantic version string, surfaced in the About page.
        BASE_DIR: Root directory of the project.
        MODELS_DIR: Directory containing all serialized model artifacts.
        ASSETS_DIR: Directory containing static assets (CSS, images, icons).
        DATASETS_DIR: Directory containing raw/processed datasets.
        MODEL_PATH: Path to the trained LightGBM model (.pkl).
        NUM_IMPUTER_PATH: Path to the fitted numerical imputer (.pkl).
        CAT_IMPUTER_PATH: Path to the fitted categorical imputer (.pkl).
        ORDINAL_ENCODER_PATH: Path to the fitted ordinal encoder (.pkl).
        FEATURE_COLUMNS_PATH: Path to the list of model input columns (.pkl).
        FEATURE_IMPORTANCE_PATH: Path to the precomputed feature importance
            table (.csv).
        STYLES_CSS_PATH: Path to the custom CSS stylesheet.
        LOGO_PATH: Path to the application logo image.
        ICONS_DIR: Directory containing UI icon assets.
        RANDOM_STATE: Global random seed used anywhere randomness is needed
            (e.g. sampling rows for display), for reproducibility.
        CACHE_TTL_SECONDS: Default TTL for Streamlit caching decorators.
    """

    APP_NAME: str = "Home Credit Risk Intelligence"
    APP_TAGLINE: str = "Enterprise Credit Default Risk Prediction Platform"
    APP_ICON: str = "🏦"
    VERSION: str = "1.0.0"

    BASE_DIR: Path = BASE_DIR
    MODELS_DIR: Path = BASE_DIR / "models"
    ASSETS_DIR: Path = BASE_DIR / "assets"
    DATASETS_DIR: Path = BASE_DIR / "datasets"

    MODEL_PATH: Path = BASE_DIR / "models" / "lightgbm_model.pkl"
    NUM_IMPUTER_PATH: Path = BASE_DIR / "models" / "num_imputer.pkl"
    CAT_IMPUTER_PATH: Path = BASE_DIR / "models" / "cat_imputer.pkl"
    ORDINAL_ENCODER_PATH: Path = BASE_DIR / "models" / "ordinal_encoder.pkl"
    FEATURE_COLUMNS_PATH: Path = BASE_DIR / "models" / "feature_columns.pkl"
    FEATURE_IMPORTANCE_PATH: Path = BASE_DIR / "models" / "feature_importance.csv"

    STYLES_CSS_PATH: Path = BASE_DIR / "assets" / "styles.css"
    LOGO_PATH: Path = BASE_DIR / "assets" / "logo.png"
    ICONS_DIR: Path = BASE_DIR / "assets" / "icons"

    RANDOM_STATE: int = 42
    CACHE_TTL_SECONDS: int = 3600


@dataclass(frozen=True)
class RiskThresholds:
    """
    Probability thresholds used to bucket a predicted default probability
    into a human-readable risk tier.

    The thresholds are expressed as the *upper bound* (exclusive) of each
    tier. A probability is classified into the first tier whose upper bound
    it falls under, e.g. a probability of 0.28 falls into MEDIUM
    (0.20 <= p < 0.45).

    Attributes:
        LOW: Upper bound for the "Low Risk" tier.
        MEDIUM: Upper bound for the "Medium Risk" tier.
        HIGH: Upper bound for the "High Risk" tier.
            Anything at or above HIGH is classified as "Very High Risk".
        decision_CUTOFF: The operating threshold used to convert a
            probability into a binary approve/decline decision. This is
            typically tuned separately from the descriptive tiers above
            (e.g. chosen to maximize business KPI such as F1 or profit),
            and defaults to the standard 0.5 cutoff.
    """

    LOW: float = 0.20
    MEDIUM: float = 0.45
    HIGH: float = 0.70
    decision_CUTOFF: float = 0.50


@dataclass(frozen=True)
class Colors:
    """
    Design-token color palette for the premium banking dashboard.

    These hex values are the single source of truth for color across the
    application: HTML/CSS components built in `utils/helper.py`, the
    generated `assets/styles.css` custom properties, and every Plotly
    chart's color arguments. Keeping them defined once in Python (rather
    than duplicated across CSS and chart code) guarantees visual
    consistency and makes a future re-theme a one-file change.

    Palette rationale:
        A deep navy/ink base evokes institutional trust (private banking,
        not a generic dashboard template). A single electric-blue accent
        carries all primary actions and interactive states. Risk states
        are the *only* place saturated color appears (emerald / amber /
        crimson), so color always carries meaning rather than decoration.

    Attributes:
        PRIMARY: Primary brand/action color (electric blue).
        PRIMARY_DARK: Darker shade of primary, used for hover/active states.
        PRIMARY_LIGHT: Lighter tint of primary, used for subtle backgrounds.
        INK: Deep navy base color, used for the main background and text
            on light surfaces.
        INK_SOFT: Slightly lighter navy, used for secondary surfaces
            (sidebar, cards) to create depth without leaving the base hue.
        SURFACE: Glass-effect card surface color (semi-transparent white
            over the ink background).
        SURFACE_BORDER: Hairline border color for glass cards.
        TEXT_PRIMARY: Primary text color on dark surfaces.
        TEXT_SECONDARY: Muted/secondary text color on dark surfaces.
        TEXT_ON_LIGHT: Text color intended for light-colored surfaces.
        SUCCESS: Low-risk / positive state color (emerald).
        WARNING: Medium-risk / caution state color (amber).
        DANGER: High-risk / negative state color (crimson).
        DANGER_DARK: Darker crimson, used for "very high risk" emphasis.
        INFO: Neutral informational accent (cyan-blue), distinct from
            PRIMARY so informational badges don't compete with CTAs.
        GRADIENT_HERO: CSS linear-gradient string for the hero banner.
        GRADIENT_CARD: CSS linear-gradient string for glass card overlays.
        CHART_SEQUENTIAL: Ordered list of hex colors for multi-series
            Plotly charts (bars, lines) that need a cohesive ramp.
        CHART_RISK: Ordered [low, medium, high, very high] colors for
            risk-tier visualizations, kept aligned with SUCCESS/WARNING/
            DANGER/DANGER_DARK above.
    """

    PRIMARY: str = "#2F6FED"
    PRIMARY_DARK: str = "#1E4FBF"
    PRIMARY_LIGHT: str = "#5B8DEF"

    INK: str = "#0B1526"
    INK_SOFT: str = "#111E33"
    SURFACE: str = "rgba(255, 255, 255, 0.06)"
    SURFACE_BORDER: str = "rgba(255, 255, 255, 0.12)"

    TEXT_PRIMARY: str = "#F4F7FB"
    TEXT_SECONDARY: str = "#9AA9C2"
    TEXT_ON_LIGHT: str = "#0B1526"

    SUCCESS: str = "#22C58B"
    WARNING: str = "#F5A623"
    DANGER: str = "#EF4B5F"
    DANGER_DARK: str = "#B0233A"
    INFO: str = "#3AB7D8"

    GRADIENT_HERO: str = (
        "linear-gradient(135deg, #0B1526 0%, #14264A 45%, #1E4FBF 100%)"
    )
    GRADIENT_CARD: str = (
        "linear-gradient(160deg, rgba(255,255,255,0.10) 0%, "
        "rgba(255,255,255,0.02) 100%)"
    )

    CHART_SEQUENTIAL: tuple[str, ...] = (
        "#2F6FED",
        "#5B8DEF",
        "#3AB7D8",
        "#22C58B",
        "#F5A623",
        "#EF4B5F",
    )

    CHART_RISK: tuple[str, str, str, str] = (
        "#22C58B",  # Low
        "#F5A623",  # Medium
        "#EF4B5F",  # High
        "#B0233A",  # Very High
    )


@dataclass(frozen=True)
class RiskLabels:
    """
    Human-readable labels and recommendation text for each risk tier.

    Attributes:
        LOW: Label for the lowest risk tier.
        MEDIUM: Label for the medium risk tier.
        HIGH: Label for the high risk tier.
        VERY_HIGH: Label for the highest risk tier.
        recommendationS: Mapping of tier label to a recommended action
            string, shown on the Prediction page alongside the result.
    """

    LOW: str = "Low Risk"
    MEDIUM: str = "Medium Risk"
    HIGH: str = "High Risk"
    VERY_HIGH: str = "Very High Risk"

    recommendationS: dict[str, str] = field(
        default_factory=lambda: {
            "Low Risk": (
                "Applicant demonstrates strong repayment capacity. "
                "Recommended for approval under standard terms."
            ),
            "Medium Risk": (
                "Applicant shows moderate risk indicators. Recommended "
                "for approval with additional verification or adjusted "
                "terms (e.g. lower limit, higher interest tier)."
            ),
            "High Risk": (
                "Applicant shows elevated default risk. Recommend manual "
                "underwriting review before any approval decision."
            ),
            "Very High Risk": (
                "Applicant shows critical default risk indicators. "
                "Recommend decline or referral to a senior credit officer."
            ),
        }
    )


#: Logical groupings of raw feature name prefixes/keywords, used by the
#: Prediction form to organize inputs into sections (Personal, Financial,
#: Employment, Housing, etc.) instead of one flat wall of fields.
FEATURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "Personal Information": (
        "CODE_GENDER",
        "DAYS_BIRTH",
        "CNT_CHILDREN",
        "NAME_FAMILY_STATUS",
        "NAME_EDUCATION_TYPE",
    ),
    "Financial Profile": (
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "NAME_INCOME_TYPE",
    ),
    "Employment": (
        "DAYS_EMPLOYED",
        "OCCUPATION_TYPE",
        "ORGANIZATION_TYPE",
    ),
    "Housing": (
        "NAME_HOUSING_TYPE",
        "DAYS_ID_PUBLISH",
        "DAYS_REGISTRATION",
    ),
    "Credit Bureau": (
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    ),
}

#: Streamlit `st.set_page_config` keyword arguments, imported once by
#: `app.py` so every page shares identical browser-tab metadata and layout.
STREAMLIT_PAGE_CONFIG: Final[dict[str, object]] = {
    "page_title": AppConfig.APP_NAME,
    "page_icon": AppConfig.APP_ICON,
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}