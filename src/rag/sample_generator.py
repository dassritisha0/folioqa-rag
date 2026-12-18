"""Generates realistic multi-page sample PDFs and internal Markdown docs for RAG testing."""

from pathlib import Path
from typing import List
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def _write_pdf(output_path: Path, title: str, pages: List[List[str]]) -> None:
    """Render a clean multi-page PDF document using ReportLab."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    width, height = letter

    for page_idx, lines in enumerate(pages, start=1):
        y = height - 60
        c.setFont("Helvetica-Bold", 15)
        c.drawString(54, y, f"{title} (Page {page_idx})")
        y -= 28

        c.setFont("Helvetica", 10.5)
        for line in lines:
            if y < 64:
                break
            if line.startswith("## "):
                y -= 6
                c.setFont("Helvetica-Bold", 12)
                c.drawString(54, y, line[3:])
                c.setFont("Helvetica", 10.5)
                y -= 18
            elif line == "":
                y -= 10
            else:
                c.drawString(54, y, line)
                y -= 15
        c.showPage()

    c.save()


def generate_sample_documents(docs_dir: Path) -> List[Path]:
    """Create sample enterprise PDFs and Markdown docs inside docs_dir."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    hr_pdf = docs_dir / "hr_remote_work_and_leave_policy.pdf"
    _write_pdf(
        hr_pdf,
        "NovaTech Enterprise HR & Remote Work Policy",
        pages=[
            [
                "## 1. Annual Paid Leave & Holidays",
                "Full-time employees receive 24 days of annual paid leave per calendar year,",
                "accruing at 2 days per month. Up to 8 unused paid leave days may be carried",
                "forward into the next calendar year; any remaining balance expires on March 31.",
                "",
                "## 2. Sick Leave & Parental Leave",
                "Employees are granted 12 days of paid sick leave annually. Medical certification",
                "is required only when sick leave exceeds 3 consecutive business days.",
                "Primary caregivers receive 26 weeks of paid parental leave, while secondary",
                "caregivers receive 6 weeks of paid parental leave within 12 months of birth.",
            ],
            [
                "## 3. Hybrid & Remote Work Guidelines",
                "NovaTech operates a hybrid work model requiring at least 3 days per week in an",
                "assigned regional hub (Tuesday, Wednesday, and Thursday are core anchor days).",
                "Core collaboration hours are 10:00 AM to 4:00 PM in the employee's local timezone.",
                "",
                "## 4. Home Office & Learning Stipend",
                "Each full-time employee is eligible for a one-time $1,000 USD home office setup",
                "stipend during onboarding and an annual $1,500 USD professional learning budget",
                "for cloud certifications, technical books, and approved conferences.",
            ],
        ],
    )
    created.append(hr_pdf)

    sec_pdf = docs_dir / "cloud_security_incident_runbook.pdf"
    _write_pdf(
        sec_pdf,
        "Cloud Security & Incident Response Runbook",
        pages=[
            [
                "## 1. Incident Severity Classification & SLAs",
                "SEV-1 (Critical): Production outage or confirmed customer data exposure.",
                "Initial engineering acknowledgement SLA is 15 minutes, with executive updates",
                "every 30 minutes until mitigation.",
                "SEV-2 (High): Partial service degradation affecting more than 10% of tenants.",
                "Initial acknowledgement SLA is 30 minutes, with status updates every 2 hours.",
                "",
                "## 2. Encryption & Key Management Standards",
                "All customer data at rest MUST be encrypted using AES-256-GCM managed via KMS.",
                "All external and service-to-service traffic MUST enforce TLS 1.3 or higher.",
                "Production API secrets and service account keys MUST be rotated every 90 days.",
            ],
            [
                "## 3. Identity, Access Control & MFA",
                "Phishing-resistant hardware MFA (FIDO2/WebAuthn) is mandatory for all cloud",
                "console logins, VPN gateways, and production Kubernetes clusters.",
                "Break-glass emergency admin sessions expire automatically after 4 hours and",
                "must be logged to the immutable SIEM audit stream.",
                "",
                "## 4. Post-Incident Review (RCA)",
                "Every SEV-1 and SEV-2 incident requires a blameless Root Cause Analysis (RCA)",
                "document published in Confluence within 48 hours of incident resolution.",
            ],
        ],
    )
    created.append(sec_pdf)

    api_md = docs_dir / "api_onboarding_guide.md"
    api_md.write_text(
        """# Engineering API & Deployment Onboarding Guide

## 1. Environments & Base URLs
- **Staging API**: `https://api.staging.novatech.internal/v2`
- **Production API**: `https://api.novatech.com/v2`

## 2. Authentication & Rate Limits
- All API calls use OAuth 2.0 Bearer JWT tokens signed with RS256.
- Access tokens expire after **60 minutes**; refresh tokens are valid for **14 days**.
- Default tenant rate limit is **600 requests per minute** per API key (burst up to 1,200 RPM for enterprise tier).

## 3. Deployment & Freeze Windows
- Pull requests require at least **2 approving code reviews** and passing CI checks before merge.
- Automated canary deployments roll out 5% -> 25% -> 100% traffic over 30 minutes.
- Production **deployment freeze** applies every Friday after 2:00 PM UTC and during the final week of Q4.
""",
        encoding="utf-8",
    )
    created.append(api_md)

    return created
