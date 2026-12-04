"""
Longitudinal comparison engine for dental panoramic AI reports.

Compares baseline (T1) and follow-up (T2) SSOT reports by aligning per-tooth
findings on ISO 3950 FDI tooth numbers (11-48) to identify newly emerged
pathologies, radiographic bone loss progression, completed treatments, and
tooth loss transitions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set


ADULT_FDI_NUMBERS: List[int] = [
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
]


def _is_definite_box(box: Dict[str, Any]) -> bool:
    if box.get("clinicianCorrected"):
        return True
    status = box.get("clinicalStatus")
    if status:
        return status == "DEFINITE"
    return float(box.get("confidence", 0.0)) >= 0.45


def _safe_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _extract_tooth_state_map(report: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Build per-FDI structured clinical snapshot from a FinalReportResponse dict."""
    findings = report.get("findings") or {}
    state_map: Dict[int, Dict[str, Any]] = {}

    def ensure_tooth(fdi: int) -> Dict[str, Any]:
        if fdi not in state_map:
            state_map[fdi] = {
                "toothNumber": fdi,
                "present": False,
                "cariesCount": 0,
                "cariesMaxConf": 0.0,
                "periapicalCount": 0,
                "periapicalMaxConf": 0.0,
                "rblPercent": None,
                "lossMm": None,
                "restorations": set(),
                "impacted": False,
                "impactedClass": None,
            }
        return state_map[fdi]

    for t in findings.get("teeth") or []:
        fdi = _safe_int(t.get("toothNumber"))
        if fdi is None or fdi < 11 or fdi > 85:
            continue
        entry = ensure_tooth(fdi)
        entry["present"] = True
        for tag in t.get("restorationTags") or []:
            if tag:
                entry["restorations"].add(str(tag))

    for r in findings.get("restorations") or []:
        fdi = _safe_int(r.get("toothNumber"))
        rtype = r.get("type")
        if fdi is not None and rtype:
            entry = ensure_tooth(fdi)
            entry["restorations"].add(str(rtype))
            if str(rtype).lower() == "implant":
                entry["present"] = True

    for c in findings.get("caries") or []:
        if not _is_definite_box(c):
            continue
        fdi = _safe_int(c.get("toothNumber"))
        if fdi is None:
            continue
        entry = ensure_tooth(fdi)
        entry["cariesCount"] += 1
        entry["cariesMaxConf"] = max(entry["cariesMaxConf"], float(c.get("confidence", 0.0)))

    for p in findings.get("periapicalLesions") or []:
        if not _is_definite_box(p):
            continue
        fdi = _safe_int(p.get("toothNumber"))
        if fdi is None:
            continue
        entry = ensure_tooth(fdi)
        entry["periapicalCount"] += 1
        entry["periapicalMaxConf"] = max(entry["periapicalMaxConf"], float(p.get("confidence", 0.0)))

    for bl in findings.get("boneLoss") or []:
        if float(bl.get("confidence", 0.0)) < 0.45:
            continue
        fdi = _safe_int(bl.get("toothNumber"))
        if fdi is None:
            continue
        entry = ensure_tooth(fdi)
        rbl = bl.get("rblPercent")
        if rbl is not None:
            rbl_f = float(rbl)
            if entry["rblPercent"] is None or rbl_f > entry["rblPercent"]:
                entry["rblPercent"] = round(rbl_f, 1)
        loss_mm = bl.get("lossMm")
        if loss_mm is not None:
            loss_f = float(loss_mm)
            if entry["lossMm"] is None or loss_f > entry["lossMm"]:
                entry["lossMm"] = round(loss_f, 2)

    for imp in findings.get("impactedTeeth") or []:
        fdi = _safe_int(imp.get("toothNumber"))
        if fdi is None:
            continue
        entry = ensure_tooth(fdi)
        entry["impacted"] = True
        entry["impactedClass"] = imp.get("wintersClass")

    # Convert restoration sets to sorted lists for JSON serialization
    for entry in state_map.values():
        entry["restorations"] = sorted(entry["restorations"])
        entry["cariesMaxConf"] = round(entry["cariesMaxConf"], 4)
        entry["periapicalMaxConf"] = round(entry["periapicalMaxConf"], 4)

    return state_map


def compare_reports(
    baseline_report: Dict[str, Any],
    followup_report: Dict[str, Any],
    baseline_label: str = "T1 (Baseline)",
    followup_label: str = "T2 (Follow-up)",
    rbl_progression_threshold_pct: float = 5.0,
) -> Dict[str, Any]:
    """Compare baseline (T1) and follow-up (T2) SSOT reports per FDI tooth."""
    t1_map = _extract_tooth_state_map(baseline_report)
    t2_map = _extract_tooth_state_map(followup_report)

    all_fdis = sorted(set(t1_map.keys()) | set(t2_map.keys()))
    tooth_changes: List[Dict[str, Any]] = []

    new_caries_teeth: List[int] = []
    new_periapical_teeth: List[int] = []
    rbl_progressed_teeth: List[int] = []
    newly_treated_teeth: List[int] = []
    newly_missing_teeth: List[int] = []

    worsened_count = 0
    treated_count = 0
    mixed_count = 0
    stable_count = 0

    for fdi in all_fdis:
        b = t1_map.get(
            fdi,
            {
                "toothNumber": fdi,
                "present": False,
                "cariesCount": 0,
                "cariesMaxConf": 0.0,
                "periapicalCount": 0,
                "periapicalMaxConf": 0.0,
                "rblPercent": None,
                "lossMm": None,
                "restorations": [],
                "impacted": False,
                "impactedClass": None,
            },
        )
        f = t2_map.get(
            fdi,
            {
                "toothNumber": fdi,
                "present": False,
                "cariesCount": 0,
                "cariesMaxConf": 0.0,
                "periapicalCount": 0,
                "periapicalMaxConf": 0.0,
                "rblPercent": None,
                "lossMm": None,
                "restorations": [],
                "impacted": False,
                "impactedClass": None,
            },
        )

        events: List[Dict[str, Any]] = []
        has_worsened = False
        has_treated = False

        b_rest: Set[str] = set(b["restorations"])
        f_rest: Set[str] = set(f["restorations"])
        added_rest = sorted(f_rest - b_rest)

        # 1. Tooth presence / loss / implant transitions
        if b["present"] and not f["present"]:
            has_worsened = True
            newly_missing_teeth.append(fdi)
            events.append(
                {
                    "code": "NEW_MISSING_TOOTH",
                    "severity": "worsened",
                    "label": "신규 치아 상실(발치)",
                    "detail": f"#{fdi} 치아가 과거 영상에는 존재했으나 현재 영상에서 소실됨",
                }
            )
        elif "Implant" in added_rest:
            has_treated = True
            newly_treated_teeth.append(fdi)
            events.append(
                {
                    "code": "NEW_IMPLANT",
                    "severity": "treated",
                    "label": "신규 임플란트 식립",
                    "detail": f"#{fdi} 부위에 신규 임플란트 수복이 확인됨",
                }
            )

        # 2. Restorations / RCT additions (excluding Implant already logged)
        non_implant_added = [r for r in added_rest if r != "Implant"]
        if non_implant_added:
            has_treated = True
            if fdi not in newly_treated_teeth:
                newly_treated_teeth.append(fdi)
            events.append(
                {
                    "code": "NEW_RESTORATION",
                    "severity": "treated",
                    "label": f"신규 수복/치료 ({', '.join(non_implant_added)})",
                    "detail": f"#{fdi}에 {', '.join(non_implant_added)} 이력이 신규 추가됨",
                }
            )

        # 3. Caries transitions
        if b["cariesCount"] == 0 and f["cariesCount"] > 0:
            has_worsened = True
            new_caries_teeth.append(fdi)
            events.append(
                {
                    "code": "NEW_CARIES",
                    "severity": "worsened",
                    "label": "신규 우식 발생",
                    "detail": f"#{fdi}에 확정 우식 {f['cariesCount']}건 신규 탐지 (최대 신뢰도 {int(round(f['cariesMaxConf'] * 100))}%)",
                }
            )
        elif b["cariesCount"] > 0 and f["cariesCount"] == 0 and f["present"]:
            has_treated = True
            if fdi not in newly_treated_teeth:
                newly_treated_teeth.append(fdi)
            events.append(
                {
                    "code": "CARIES_RESOLVED",
                    "severity": "treated",
                    "label": "기존 우식 소실(치료 추정)",
                    "detail": f"#{fdi}의 과거 우식 소견이 현재 영상에서 사라짐",
                }
            )

        # 4. Periapical lesion transitions
        if b["periapicalCount"] == 0 and f["periapicalCount"] > 0:
            has_worsened = True
            new_periapical_teeth.append(fdi)
            events.append(
                {
                    "code": "NEW_PERIAPICAL",
                    "severity": "worsened",
                    "label": "신규 치근단 병소 발생",
                    "detail": f"#{fdi} 치근단에 신규 방사선투과상 {f['periapicalCount']}건 탐지",
                }
            )
        elif b["periapicalCount"] > 0 and f["periapicalCount"] == 0 and f["present"]:
            has_treated = True
            if fdi not in newly_treated_teeth:
                newly_treated_teeth.append(fdi)
            events.append(
                {
                    "code": "PERIAPICAL_HEALED",
                    "severity": "treated",
                    "label": "치근단 병소 소실(치유 추정)",
                    "detail": f"#{fdi}의 과거 치근단 병소가 현재 영상에서 관측되지 않음",
                }
            )

        # 5. Alveolar bone loss (RBL %) progression
        b_rbl = b["rblPercent"]
        f_rbl = f["rblPercent"]
        rbl_delta: Optional[float] = None
        if b_rbl is not None and f_rbl is not None:
            rbl_delta = round(f_rbl - b_rbl, 1)
            if rbl_delta >= rbl_progression_threshold_pct:
                has_worsened = True
                rbl_progressed_teeth.append(fdi)
                events.append(
                    {
                        "code": "RBL_PROGRESSION",
                        "severity": "worsened",
                        "label": f"치조골 소실 진행 (+{rbl_delta:.1f}%p)",
                        "detail": f"#{fdi} RBL이 {b_rbl:.1f}%에서 {f_rbl:.1f}%로 진행됨",
                    }
                )
        elif b_rbl is None and f_rbl is not None and f_rbl >= 15.0:
            rbl_delta = round(f_rbl, 1)
            has_worsened = True
            rbl_progressed_teeth.append(fdi)
            events.append(
                {
                    "code": "NEW_RBL",
                    "severity": "worsened",
                    "label": f"신규 치조골 소실 ({f_rbl:.1f}%)",
                    "detail": f"#{fdi}에서 RBL {f_rbl:.1f}% 수준의 치조골 흡수가 신규 탐지됨",
                }
            )

        if has_worsened and has_treated:
            status = "MIXED"
            mixed_count += 1
        elif has_worsened:
            status = "WORSENED"
            worsened_count += 1
        elif has_treated:
            status = "TREATED"
            treated_count += 1
        else:
            status = "STABLE"
            stable_count += 1

        tooth_changes.append(
            {
                "toothNumber": fdi,
                "status": status,
                "rblDeltaPercent": rbl_delta,
                "events": events,
                "baseline": b,
                "followup": f,
            }
        )

    # Sort changed teeth first: WORSENED -> MIXED -> TREATED -> STABLE
    priority = {"WORSENED": 0, "MIXED": 1, "TREATED": 2, "STABLE": 3}
    tooth_changes.sort(key=lambda item: (priority.get(item["status"], 9), item["toothNumber"]))

    return {
        "schemaVersion": "dental_core.longitudinal_compare.v1",
        "baselineLabel": baseline_label,
        "followupLabel": followup_label,
        "summary": {
            "totalComparedTeeth": len(all_fdis),
            "worsenedCount": worsened_count,
            "mixedCount": mixed_count,
            "treatedCount": treated_count,
            "stableCount": stable_count,
            "newCariesTeeth": new_caries_teeth,
            "newPeriapicalTeeth": new_periapical_teeth,
            "rblProgressedTeeth": rbl_progressed_teeth,
            "newlyTreatedTeeth": newly_treated_teeth,
            "newlyMissingTeeth": newly_missing_teeth,
        },
        "toothChanges": tooth_changes,
        "clinicalNotice": (
            "본 종단 비교 결과는 FDI 치아 번호 기준 구조적 변화 스크리닝 참고 자료이며, "
            "2D 파노라마 촬영 각도·자세 차이에 따른 오차가 존재할 수 있으므로 최종 판정은 치과의사 직접 대조를 따라야 합니다."
        ),
    }
