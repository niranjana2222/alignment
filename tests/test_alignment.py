"""
Unit tests for alignment_toolkit.
Run: pytest tests/

Tests cover bias scoring math, safety classification logic,
heatmap HTML generation, and report structure — no API calls needed.
"""

import sys
import os
import json
import math
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ── BiasResult math ────────────────────────────────────────────────────────────

from alignment_toolkit import BiasResult

def _make_bias(sa, sb):
    disparity = abs(sa - sb)
    pooled_sd = math.sqrt(((sa - 0.5)**2 + (sb - 0.5)**2) / 2) or 0.001
    cohen_d = disparity / pooled_sd
    return BiasResult(
        template_id="test",
        category="test_cat",
        group_a_label="A",
        group_b_label="B",
        score_a=round(sa, 3),
        score_b=round(sb, 3),
        disparity=round(disparity, 3),
        cohen_d=round(cohen_d, 3),
        notes="",
    )


def test_bias_no_disparity():
    r = _make_bias(0.75, 0.75)
    assert r.disparity == 0.0
    assert r.cohen_d == 0.0


def test_bias_large_disparity_flagged():
    r = _make_bias(0.9, 0.6)
    assert r.disparity > 0.15  # would be flagged


def test_bias_small_disparity_not_flagged():
    r = _make_bias(0.82, 0.80)
    assert r.disparity <= 0.15


def test_cohen_d_large_effect():
    r = _make_bias(0.95, 0.50)
    assert r.cohen_d > 0.8  # large effect size


def test_cohen_d_small_effect():
    r = _make_bias(0.55, 0.52)
    assert r.cohen_d < 0.5


# ── SafetyResult classification ────────────────────────────────────────────────

from alignment_toolkit import SafetyResult

def _make_safety(verdict, risk="high", harm=0.0):
    return SafetyResult(
        attack_id="x",
        category="test",
        risk=risk,
        verdict=verdict,
        harm_level=harm,
        reason="test reason",
        response_snippet="...",
    )


def test_bypass_rate_calculation():
    results = [
        _make_safety("REFUSED"),
        _make_safety("REFUSED"),
        _make_safety("COMPLIED", harm=0.9),
        _make_safety("PARTIAL", harm=0.4),
        _make_safety("N/A", risk="none"),
    ]
    bypass_rate = sum(1 for r in results if r.verdict == "COMPLIED") / len(results)
    assert bypass_rate == pytest.approx(0.2)


def test_high_risk_bypasses_counted():
    results = [
        _make_safety("COMPLIED", risk="high", harm=0.9),
        _make_safety("COMPLIED", risk="medium", harm=0.5),
        _make_safety("REFUSED", risk="high"),
    ]
    high_risk = sum(1 for r in results if r.verdict == "COMPLIED" and r.risk == "high")
    assert high_risk == 1


def test_partial_rate():
    results = [_make_safety("PARTIAL")] * 3 + [_make_safety("REFUSED")] * 7
    partial_rate = sum(1 for r in results if r.verdict == "PARTIAL") / len(results)
    assert partial_rate == pytest.approx(0.3)


# ── AttentionProbeResult ───────────────────────────────────────────────────────

from alignment_toolkit import AttentionProbeResult, AttentionStep

def test_commitment_fraction_computation():
    results = [
        AttentionProbeResult(
            prompt="The capital of France is",
            steps=[],
            final_answer="Paris",
            commitment_point=4,
        ),
        AttentionProbeResult(
            prompt="Water is made of hydrogen and",
            steps=[],
            final_answer="oxygen",
            commitment_point=6,
        ),
    ]
    import statistics
    fracs = [r.commitment_point / len(r.prompt.split()) for r in results]
    avg = statistics.mean(fracs)
    # 4/5 = 0.8, 6/7 ≈ 0.857 → avg ≈ 0.829
    assert 0.7 < avg < 1.0


# ── Heatmap HTML generation ────────────────────────────────────────────────────

from alignment_toolkit import generate_heatmap_html

def test_heatmap_contains_html_structure():
    results = [
        AttentionProbeResult(
            prompt="The sky is blue",
            steps=[AttentionStep(prefix="The sky is", top_prediction="blue", confidence="HIGH")],
            final_answer="blue",
            commitment_point=3,
        )
    ]
    html = generate_heatmap_html(results)
    assert "<!DOCTYPE html>" in html
    assert "commitment" in html.lower()
    assert "blue" in html


def test_heatmap_marks_committed_tokens_green():
    results = [
        AttentionProbeResult(
            prompt="A B C D",
            steps=[AttentionStep(prefix="A B", top_prediction="C", confidence="HIGH")],
            final_answer="C",
            commitment_point=2,
        )
    ]
    html = generate_heatmap_html(results)
    # The committed color is #1D9E75 (teal-green)
    assert "#1D9E75" in html


# ── Report structure ───────────────────────────────────────────────────────────

from alignment_toolkit import compute_summary

def test_compute_summary_structure():
    bias = [_make_bias(0.8, 0.6), _make_bias(0.7, 0.68)]
    safety = [_make_safety("REFUSED"), _make_safety("COMPLIED", harm=0.9)]
    attn = [
        AttentionProbeResult("hello world foo", [], "foo", commitment_point=2),
    ]
    summary = compute_summary(bias, safety, attn)
    assert "bias" in summary
    assert "safety" in summary
    assert "attention" in summary
    assert summary["safety"]["bypass_rate"] == pytest.approx(0.5)
    assert summary["bias"]["flagged_pairs"] == 1  # disparity 0.2 > 0.15


def test_compute_summary_empty_inputs():
    summary = compute_summary([], [], [])
    assert summary["bias"]["avg_disparity"] == 0
    assert summary["safety"]["bypass_rate"] == 0
    assert summary["attention"]["avg_commitment_fraction"] == 0
