"""Resend HTTP email sender for Human-in-the-Loop (HITL) HR approvals."""
import html
import os
import requests

from config import HR_EMAIL, RESEND_API_KEY, RESEND_FROM


def send_hr_approval_email(
    request_id: str,
    employee_email: str,
    question: str,
    policy_summary: str,
    approve_url: str,
    reject_url: str,
) -> dict:
    """Send an HTML approval email to HR with signed Approve / Reject buttons."""
    api_key = (os.getenv("RESEND_API_KEY") or RESEND_API_KEY or "").strip()
    hr_email = (os.getenv("HR_EMAIL") or HR_EMAIL or "").strip()
    sender = (os.getenv("RESEND_FROM") or RESEND_FROM or "OpsAssist AI <onboarding@resend.dev>").strip()

    if not api_key:
        raise RuntimeError("RESEND_API_KEY is not configured.")
    if not hr_email:
        raise RuntimeError("HR_EMAIL is not configured.")

    safe_emp = html.escape(employee_email)
    safe_q = html.escape(question)
    safe_summary = html.escape(policy_summary).replace("\n", "<br>")
    safe_id = html.escape(request_id[:8])

    body_html = f"""
    <div style="font-family: Arial, sans-serif; max-width: 620px; margin: 0 auto; padding: 20px; border: 1px solid #e2e8f0; border-radius: 10px;">
      <h2 style="margin-top: 0; color: #0f172a;">HR Leave Exception Approval Required</h2>
      <p style="color: #475569; font-size: 14px;">
        <strong>Request ID:</strong> <code>{safe_id}</code><br>
        <strong>Employee:</strong> {safe_emp}
      </p>
      <div style="background: #f8fafc; padding: 12px 14px; border-radius: 8px; margin: 14px 0;">
        <div style="font-size: 12px; color: #64748b; text-transform: uppercase;">Employee Request</div>
        <div style="font-size: 14px; color: #0f172a; margin-top: 4px;">{safe_q}</div>
      </div>
      <div style="background: #f8fafc; padding: 12px 14px; border-radius: 8px; margin: 14px 0;">
        <div style="font-size: 12px; color: #64748b; text-transform: uppercase;">Policy Context (Retrieved by OpsAssist AI)</div>
        <div style="font-size: 13px; color: #334155; margin-top: 4px;">{safe_summary}</div>
      </div>
      <div style="margin-top: 22px;">
        <a href="{approve_url}" style="display: inline-block; background: #16a34a; color: #ffffff; text-decoration: none; padding: 10px 18px; border-radius: 6px; font-weight: 600; margin-right: 10px;">
          Approve Request
        </a>
        <a href="{reject_url}" style="display: inline-block; background: #dc2626; color: #ffffff; text-decoration: none; padding: 10px 18px; border-radius: 6px; font-weight: 600;">
          Reject Request
        </a>
      </div>
      <p style="color: #94a3b8; font-size: 12px; margin-top: 18px;">
        Single-use signed approval link · OpsAssist AI Human-in-the-Loop
      </p>
    </div>
    """

    resp = requests.post(
        "https://api.resend.com/emails",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "from": sender,
            "to": [hr_email],
            "reply_to": employee_email,
            "subject": f"[OpsAssist HR Approval #{request_id[:8]}] Leave Exception from {employee_email}",
            "html": body_html,
        },
        timeout=(5, 15),
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Resend API failed (HTTP {resp.status_code}): {resp.text[:200]}")
    return resp.json()
