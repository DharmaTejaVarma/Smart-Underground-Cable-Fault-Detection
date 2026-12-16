"""Natural-language request parser converting prompts into structured dataset specs."""

from __future__ import annotations

import re
from typing import Any

from src.agents.state import ParsedDatasetRequest
from src.simulation.base import OperatingClass

_CLASS_PATTERNS: list[tuple[OperatingClass, tuple[str, ...]]] = [
    (
        OperatingClass.HEALTHY,
        (
            r"\bhealthy\b",
            r"\bno[\s_-]?fault\b",
            r"\bfault[\s_-]?free\b",
            r"\bnormal\s+operation\b",
        ),
    ),
    (
        OperatingClass.LLG,
        (
            r"\bllg\b",
            r"\bdlg\b",
            r"\bdouble[\s_-]+line[\s_-]+to[\s_-]+ground\b",
            r"\bdouble[\s_-]+line[\s_-]+ground\b",
            r"\btwo[\s_-]+phase[\s_-]+to[\s_-]+ground\b",
        ),
    ),
    (
        OperatingClass.LLL,
        (
            r"\blll[g]?\b",
            r"\bthree[\s_-]+phase[\s_-]+fault\b",
            r"\b3[\s_-]+phase[\s_-]+fault\b",
            r"\bsymmetrical[\s_-]+fault\b",
        ),
    ),
    (
        OperatingClass.HIGH_R,
        (
            r"\bhigh[\s_-]*r\b",
            r"\bhigh[\s_-]+resistance\b",
            r"\bhigh[\s_-]+impedance\b",
            r"\bhif\b",
        ),
    ),
    (
        OperatingClass.LG,
        (
            r"\b(?:s)?lg\b",
            r"\bsingle[\s_-]+line[\s_-]+to[\s_-]+ground\b",
            r"\bline[\s_-]+to[\s_-]+ground\b",
            r"\bline[\s_-]+ground\b",
        ),
    ),
    (
        OperatingClass.LL,
        (
            r"\bll\b",
            r"\bline[\s_-]+to[\s_-]+line\b",
            r"\bline[\s_-]+line\b",
            r"\bphase[\s_-]+to[\s_-]+phase\b",
        ),
    ),
]

_ALL_CLASSES_PATTERN = re.compile(
    r"\b(?:all\s+(?:6|six)?\s*(?:operating\s+|fault\s+)?classes|all\s+fault\s+types)\b",
    re.IGNORECASE,
)


def _extract_sample_count(text: str) -> int | None:
    """Extract requested total sample/scenario count without misreading physical units."""
    # Match explicit "<N> ... samples/scenarios/waveforms/cases/examples/records".
    explicit = re.search(
        r"\b(\d{1,3}(?:,\d{3})+|\d+)\s*(?:k\b)?\s*"
        r"(?:[a-zA-Z0-9_-]+\s+){0,5}?"
        r"(?:samples?|scenarios?|waveforms?|cases?|examples?|records?)\b",
        text,
        re.IGNORECASE,
    )
    if explicit:
        raw_num = explicit.group(1).replace(",", "")
        val = int(raw_num)
        if re.search(rf"\b{re.escape(explicit.group(1))}\s*k\b", explicit.group(0), re.IGNORECASE):
            val *= 1000
        return val

    # Match "10k" or "generate 500" when not followed by physical units (km, kv, hz, khz, ohm, mw).
    compact_k = re.search(r"\b(\d+)\s*k\s+(?!v\b|hz\b|m\b|w\b)", text, re.IGNORECASE)
    if compact_k:
        return int(compact_k.group(1)) * 1000

    verb_num = re.search(
        r"\b(?:generate|create|produce|build|simulate)\s+(\d{1,3}(?:,\d{3})+|\d+)"
        r"(?!\s*(?:km|kv|hz|khz|ohm|ohms|mw|ms|s|deg|degrees?)\b)",
        text,
        re.IGNORECASE,
    )
    if verb_num:
        return int(verb_num.group(1).replace(",", ""))

    return None


def _extract_range(text: str, keywords: str, unit_pattern: str) -> tuple[float, float] | None:
    """Extract numeric (min, max) range associated with keywords and physical units."""
    num = r"(\d+(?:\.\d+)?)"
    patterns = [
        rf"(?:{keywords})[^.\n;]{{0,40}}?(?:from|between)?\s*{num}\s*(?:to|-|and)\s*{num}\s*(?:{unit_pattern})",
        rf"{num}\s*(?:to|-)\s*{num}\s*(?:{unit_pattern})[^.\n;]{{0,25}}?(?:{keywords})",
    ]
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            low, high = float(match.group(1)), float(match.group(2))
            return (low, high)
    return None


def _extract_operating_classes(text: str) -> list[OperatingClass]:
    """Extract unique operating classes preserving canonical order."""
    if _ALL_CLASSES_PATTERN.search(text):
        return list(OperatingClass)

    found: list[OperatingClass] = []
    for op_class, patterns in _CLASS_PATTERNS:
        if any(re.search(pat, text, re.IGNORECASE) for pat in patterns):
            if op_class not in found:
                found.append(op_class)

    # Preserve canonical enum order.
    ordered = [op for op in OperatingClass if op in found]
    return ordered


def _extract_single_value(text: str, pattern: str) -> float | None:
    match = re.search(pattern, text, re.IGNORECASE)
    return float(match.group(1)) if match else None


class NaturalLanguageRequestParser:
    """Parses natural-language dataset generation requests into ParsedDatasetRequest."""

    def parse(
        self,
        prompt: str,
        *,
        clarifications: dict[str, Any] | str | None = None,
    ) -> ParsedDatasetRequest:
        """Extract counts, classes, physical bounds, and missing essential configuration."""
        combined_text = prompt.strip()
        if isinstance(clarifications, str) and clarifications.strip():
            combined_text = f"{combined_text}. {clarifications.strip()}"

        notes: list[str] = []
        total_samples = _extract_sample_count(combined_text)
        operating_classes = _extract_operating_classes(combined_text)

        dist_range = _extract_range(
            combined_text, r"distance(?:s)?|location(?:s)?", r"km|kilometers?"
        )
        std_res_range = _extract_range(
            combined_text, r"(?<!high[\s_-])resistance(?:s)?|fault\s+resistance", r"ohm(?:s)?|Ω"
        )
        high_r_range = _extract_range(
            combined_text, r"high[\s_-]*r(?:\s+resistance)?|high[\s_-]+resistance", r"ohm(?:s)?|Ω"
        )
        angle_range = _extract_range(
            combined_text, r"inception\s+angle(?:s)?|angle(?:s)?", r"deg(?:rees?)?|°"
        )
        load_mw_range = _extract_range(
            combined_text, r"load(?:ing)?(?:\s+power)?", r"mw"
        )
        load_pf_range = _extract_range(
            combined_text, r"power\s+factor|\bpf\b", r""
        )

        # Single-value overrides (cable length, voltage, sampling frequency, seed)
        cable_length: float | None = None
        len_match = re.search(
            r"(?:(\d+(?:\.\d+)?)\s*km\s+(?:(?:\d+(?:\.\d+)?\s*kv|xlpe|pilc|epr|underground|reference)\s+){0,4}cable|"
            r"cable\s+length\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*km)",
            combined_text,
            re.IGNORECASE,
        )
        if len_match:
            cable_length = float(len_match.group(1) or len_match.group(2))
        rated_voltage = _extract_single_value(
            combined_text, r"(\d+(?:\.\d+)?)\s*kv\b"
        )
        sampling_khz = _extract_single_value(
            combined_text, r"(\d+(?:\.\d+)?)\s*khz\b"
        )
        sampling_hz = sampling_khz * 1000.0 if sampling_khz is not None else None
        seed_val = _extract_single_value(combined_text, r"\bseed\s*(?:=|:)?\s*(\d+)\b")

        vary_cable_pct = _extract_single_value(
            combined_text, r"(?:±|\+/-|variation\s*(?:of)?)\s*(\d+(?:\.\d+)?)\s*%"
        )
        vary_cable = bool(
            re.search(r"cable\s+(?:parameter\s+)?variations?", combined_text, re.IGNORECASE)
            or vary_cable_pct is not None
        )

        # Explicit adapter preference
        adapter: str | None = None
        if re.search(r"\bmatlab\b|\bsimulink\b", combined_text, re.IGNORECASE):
            adapter = "matlab"
        elif re.search(r"\bpython\b", combined_text, re.IGNORECASE):
            adapter = "python"

        # Output format preference
        output_format: str = "npz"
        if re.search(r"\bparquet\b", combined_text, re.IGNORECASE):
            output_format = "parquet"
        elif re.search(r"\bcsv\b", combined_text, re.IGNORECASE):
            output_format = "csv"

        # Apply structured dictionary clarifications if supplied.
        class_mode: str = "balanced"
        class_weights: dict[OperatingClass, float] | None = None
        class_counts: dict[OperatingClass, int] | None = None
        dataset_name: str | None = None

        if isinstance(clarifications, dict):
            if clarifications.get("total_samples") is not None:
                total_samples = int(clarifications["total_samples"])
                notes.append("Applied clarified total_samples.")
            if clarifications.get("operating_classes") is not None:
                normalized_classes: list[OperatingClass] = []
                for item in clarifications["operating_classes"]:
                    if isinstance(item, OperatingClass):
                        normalized_classes.append(item)
                    else:
                        token = str(item).strip().upper().replace("-", "_").replace(" ", "_")
                        if token == "HIGHR":
                            token = "HIGH_R"
                        normalized_classes.append(OperatingClass(token))
                operating_classes = normalized_classes
                notes.append("Applied clarified operating_classes.")
            if clarifications.get("class_distribution_mode") is not None:
                class_mode = clarifications["class_distribution_mode"]
            if clarifications.get("class_weights") is not None:
                class_weights = {
                    OperatingClass(k.upper()) if isinstance(k, str) else k: float(v)
                    for k, v in clarifications["class_weights"].items()
                }
                class_mode = "weights"
            if clarifications.get("class_counts") is not None:
                class_counts = {
                    OperatingClass(k.upper()) if isinstance(k, str) else k: int(v)
                    for k, v in clarifications["class_counts"].items()
                }
                class_mode = "counts"
            if clarifications.get("fault_location_km_range") is not None:
                val = clarifications["fault_location_km_range"]
                dist_range = (float(val[0]), float(val[1]))
            if clarifications.get("fault_resistance_ohm_range") is not None:
                val = clarifications["fault_resistance_ohm_range"]
                std_res_range = (float(val[0]), float(val[1]))
            if clarifications.get("load_power_mw_range") is not None:
                val = clarifications["load_power_mw_range"]
                load_mw_range = (float(val[0]), float(val[1]))
            if clarifications.get("random_seed") is not None:
                seed_val = float(clarifications["random_seed"])
            if clarifications.get("cable_variation_pct") is not None:
                vary_cable = True
                vary_cable_pct = float(clarifications["cable_variation_pct"]) * 100.0
            if clarifications.get("dataset_name") is not None:
                dataset_name = str(clarifications["dataset_name"])

        # Check for missing essential configuration items.
        missing: list[str] = []
        questions: list[str] = []
        if total_samples is None:
            missing.append("total_samples")
            questions.append(
                "How many total synthetic samples should be generated (e.g., 120 or 10,000)?"
            )
        if not operating_classes:
            missing.append("operating_classes")
            questions.append(
                "Which operating classes should be included (e.g., HEALTHY, LG, LL, LLG, LLL, HIGH_R, or 'all classes')?"
            )

        if re.search(r"\bcustom\s+(?:weights|distribution|counts)\b", combined_text, re.IGNORECASE) and (
            class_weights is None and class_counts is None
        ):
            missing.append("class_distribution")
            questions.append(
                "You requested a custom class distribution; please specify class_weights or class_counts per operating class."
            )

        vary_distances = bool(
            dist_range is not None
            or re.search(r"\bdistance|\blocation|\bvarying|\bdifferent\b", combined_text, re.IGNORECASE)
        )
        vary_resistances = bool(
            std_res_range is not None
            or high_r_range is not None
            or re.search(r"\bresistance|\bvarying|\bdifferent\b", combined_text, re.IGNORECASE)
        )
        vary_loading = bool(
            load_mw_range is not None
            or load_pf_range is not None
            or re.search(r"\bload|\bloading|\bvarying|\bdifferent\b", combined_text, re.IGNORECASE)
        )

        return ParsedDatasetRequest(
            raw_prompt=prompt,
            total_samples=total_samples,
            operating_classes=operating_classes,
            class_distribution_mode=class_mode,  # type: ignore[arg-type]
            class_weights=class_weights,
            class_counts=class_counts,
            fault_location_km_range=dist_range,
            fault_resistance_ohm_range=std_res_range,
            high_r_resistance_ohm_range=high_r_range,
            inception_angle_deg_range=angle_range,
            load_power_mw_range=load_mw_range,
            load_power_factor_range=load_pf_range,
            vary_distances=vary_distances,
            vary_resistances=vary_resistances,
            vary_loading=vary_loading,
            vary_inception_angle=True,
            vary_cable_parameters=vary_cable,
            cable_variation_pct=(vary_cable_pct / 100.0 if vary_cable_pct is not None else None),
            cable_length_km=cable_length,
            rated_voltage_kv=rated_voltage,
            sampling_rate_hz=sampling_hz,
            random_seed=int(seed_val) if seed_val is not None else None,
            adapter=adapter,  # type: ignore[arg-type]
            output_format=output_format,  # type: ignore[arg-type]
            dataset_name=dataset_name,
            missing_essential_fields=missing,
            clarification_questions=questions,
            extraction_notes=notes,
        )
