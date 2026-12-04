"""Resolve report locale once; translate only deterministic presentation labels."""

from typing import Literal, TypeAlias

ReportLanguage: TypeAlias = Literal["en", "vi"]


def resolve_report_language(asset_type: str | None, output_language: str | None) -> ReportLanguage:
    language = (output_language or "").strip().casefold()
    return "vi" if asset_type == "crypto" and language == "vietnamese" else "en"


def label(language: ReportLanguage, english: str, vietnamese: str) -> str:
    return vietnamese if language == "vi" else english


def localized_labels(text: str, language: ReportLanguage) -> str:
    if language == "en":
        return text
    labels = {
        "Analysis date": "Ngày phân tích",
        "Rating": "Thiên hướng mô hình (Rating)",
        "Generated": "Thời điểm tạo",
        "Analysts": "Nhóm phân tích",
        "Data vendors": "Nguồn dữ liệu",
        "Memory log": "Nhật ký bộ nhớ",
        "Observed evidence": "Bằng chứng quan sát",
        "Authority": "Thẩm quyền",
        "Execution": "Thực thi",
        "Purpose": "Mục đích",
        "Actionable surface": "Phạm vi quyết định",
        "Catalog": "Danh mục",
        "Status": "Trạng thái",
        "Window": "Khoảng thời gian",
        "Source": "Nguồn",
        "Provenance": "Thông tin nguồn",
        "Missing conditions": "Điều kiện còn thiếu",
        "Source failure": "Lỗi nguồn",
        "Detector errors": "Lỗi bộ phát hiện",
    }
    lines = []
    for line in text.splitlines():
        prefix, separator, value = line.partition(":")
        key = prefix.removeprefix("- ")
        lines.append(("- " + labels[key] + separator + value) if key in labels else line)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
