"""Generate a small set of FICTIONAL company PDFs ("Acme Corp") for trying the assistant.

    python scripts/make_sample_docs.py samples

Content is invented for testing; it is not real policy or legal text. Facts are chosen so
that some questions need the documents only, and some also need a live API (currency, holidays).
"""
from __future__ import annotations

import sys
from pathlib import Path

from fpdf import FPDF

DOCS = {
    "Travel_and_Expense_Policy.pdf": [
        ("1. Purpose", "This policy explains what Acme Corp reimburses when employees travel for business. "
         "All employees, contractors and interns are covered. Travel must be approved by the line manager before booking."),
        ("2. Hotel limits", "Hotel stays are reimbursed up to USD 200 per night in standard cities and up to USD 320 per night "
         "in high-cost cities (New York, London, San Francisco, Tokyo, Zurich). Stays above the limit need written approval "
         "from the department head before the trip. Room service and minibar charges are never reimbursed."),
        ("3. Meals and per diem", "Employees receive a daily meal allowance of USD 65 when travelling domestically and EUR 55 when "
         "travelling in the Eurozone. Alcohol is not reimbursable. Receipts are required for any single meal above USD 25."),
        ("4. Flights", "Economy class is required for flights shorter than 6 hours. Business class is allowed for flights of 6 hours or "
         "longer, with VP approval. Book at least 14 days ahead where possible. Cancelled flights must be reported to the travel desk within 24 hours."),
        ("5. Submitting expenses", "Submit your expense report within 30 days of returning from the trip. Reports submitted later than 60 days "
         "after the expense will not be reimbursed. Approved claims are paid with the next monthly payroll run."),
    ],
    "Leave_and_Time_Off_Policy.pdf": [
        ("1. Annual leave", "Full-time employees receive 24 days of paid annual leave per calendar year. Leave accrues monthly. "
         "Up to 5 unused days may be carried over into the next year and must be used before 31 March."),
        ("2. Sick leave", "Employees receive 10 days of paid sick leave per year. A medical certificate is required for absences of "
         "3 or more consecutive days. Tell your manager before your normal start time on the first day of absence."),
        ("3. Parental leave", "Primary caregivers receive 16 weeks of fully paid parental leave. Secondary caregivers receive 6 weeks. "
         "Leave can be taken any time in the first 12 months after birth or adoption."),
        ("4. Public holidays", "Employees are entitled to the official public holidays of the country where they are employed. "
         "Public holidays are not deducted from annual leave. If a holiday falls on a weekend, no substitute day is granted "
         "unless local law requires it."),
        ("5. Requesting leave", "Request leave in the HR portal at least 10 working days ahead for absences longer than 5 days. "
         "Managers must answer within 3 working days."),
    ],
    "Master_Services_Agreement_Northwind.pdf": [
        ("1. Parties and term", "This Master Services Agreement is between Acme Corp (the Customer) and Northwind Software Ltd (the Supplier). "
         "It starts on 1 January 2026 and runs for an initial term of 36 months. It renews automatically for 12-month periods "
         "unless either party gives 90 days written notice before the renewal date."),
        ("2. Fees and payment", "The Customer pays the Supplier a subscription fee of USD 480,000 per year, invoiced quarterly in advance. "
         "Invoices are payable within 45 days of receipt. Late payments accrue interest at 1.5 percent per month."),
        ("3. Service levels", "The Supplier guarantees 99.9 percent monthly uptime. If uptime falls below 99.9 percent, the Customer "
         "receives a service credit of 5 percent of the monthly fee; below 99.0 percent the credit is 15 percent."),
        ("4. Termination", "Either party may terminate for material breach if the breach is not cured within 30 days of written notice. "
         "The Customer may terminate for convenience after the first 12 months with 180 days notice and payment of a termination "
         "fee equal to 3 months of fees."),
        ("5. Liability", "Each party's total liability under this agreement is limited to the fees paid in the 12 months before the claim. "
         "This cap does not apply to breach of confidentiality, data protection obligations or intentional misconduct. "
         "Neither party is liable for indirect or consequential loss."),
        ("6. Governing law", "This agreement is governed by the laws of England and Wales. Disputes are first escalated to senior "
         "executives for 30 days and then to the courts of London."),
    ],
    "Information_Security_Standard.pdf": [
        ("1. Passwords and MFA", "Passwords must be at least 14 characters. Multi-factor authentication is mandatory for all systems "
         "that hold customer data, and for all remote access. Shared accounts are prohibited."),
        ("2. Encryption", "Customer data must be encrypted at rest with AES-256 and in transit with TLS 1.2 or higher. Encryption keys "
         "are rotated every 12 months and stored in the managed key vault, never in source code."),
        ("3. Incident reporting", "Any suspected security incident must be reported to the Security Operations Centre within 1 hour of discovery. "
         "The SOC decides whether it is a reportable breach. Regulators must be notified within 72 hours of confirming a personal data breach."),
        ("4. Data classification", "Data is classified as Public, Internal, Confidential or Restricted. Restricted data (customer personal data, "
         "payment data, unreleased financials) may not be copied to personal devices or sent over personal email."),
        ("5. Retention", "Customer support tickets are kept for 3 years. Contracts are kept for 7 years after expiry. Backups are retained for 35 days."),
    ],
    "Payments_API_Runbook.pdf": [
        ("1. Overview", "The Payments API handles card authorisations for all Acme storefronts. It runs on three regions behind a global load balancer. "
         "The on-call rotation is documented in the engineering wiki."),
        ("2. Rate limits", "Each API key is limited to 100 requests per second with a burst of 200. Requests above the limit receive HTTP 429 with a "
         "Retry-After header. Clients must retry with exponential backoff starting at 500 milliseconds and give up after 5 attempts."),
        ("3. Deployment", "Deploys happen through the CI pipeline only. Production deploys are blocked on Fridays after 14:00 UTC. "
         "Every deploy starts as a 5 percent canary for 15 minutes; roll back automatically if the error rate exceeds 1 percent."),
        ("4. Incident response", "For a Severity 1 incident, page the on-call engineer immediately, open an incident channel, and post a status "
         "update every 30 minutes. A written post-incident review is due within 5 working days."),
        ("5. Database failover", "The primary database fails over automatically to the replica in the same region in under 60 seconds. "
         "If the whole region is unavailable, traffic is moved to the next region by the on-call engineer using the failover script."),
    ],
}


def make_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.multi_cell(0, 10, title.replace("_", " "), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(0, 6, "Acme Corp - FICTIONAL SAMPLE DOCUMENT for testing only", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    for i, (heading, body) in enumerate(sections):
        if i and i % 2 == 0:
            pdf.add_page()        # two sections per page, so citations land on different pages
        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)
    pdf.output(str(path))


def main(out: str = "samples") -> None:
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    for name, sections in DOCS.items():
        make_pdf(folder / name, name.removesuffix(".pdf"), sections)
        print("wrote", folder / name)


if __name__ == "__main__":
    main(*sys.argv[1:2])
