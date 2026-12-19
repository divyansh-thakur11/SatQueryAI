"""
smtp_service.py — Handles sending action reports via email.
Supports a DEMO MODE that logs to console if SMTP credentials are not configured.
"""
import logging
import os
import smtplib
from email.message import EmailMessage
from typing import Tuple

from models.action_models import ActionReport

logger = logging.getLogger(__name__)

class SMTPService:
    def __init__(self):
        self.host = os.getenv("SMTP_HOST", "")
        self.port = int(os.getenv("SMTP_PORT", "587"))
        self.username = os.getenv("SMTP_USERNAME", "")
        self.password = os.getenv("SMTP_PASSWORD", "")
        self.from_email = os.getenv("SMTP_FROM", "satquery-alerts@example.com")
        
        self.is_demo_mode = not bool(self.host and self.username and self.password)

    def send_report(self, report: ActionReport, recipient_email: str) -> Tuple[bool, str]:
        """
        Sends the ActionReport to the recipient.
        Returns a tuple of (success, message).
        """
        subject = f"[SatQuery AI Action Alert] {report.observation.title} - {report.report_id}"
        body = report.report_body
        
        if self.is_demo_mode:
            logger.info("=== DEMO MODE: SMTP Email Intercepted ===")
            logger.info(f"To: {recipient_email}")
            logger.info(f"From: {self.from_email}")
            logger.info(f"Subject: {subject}")
            logger.info("Body:")
            logger.info(body)
            logger.info("=========================================")
            return True, "Email successfully simulated in DEMO MODE."
            
        try:
            msg = EmailMessage()
            msg.set_content(body)
            msg["Subject"] = subject
            msg["From"] = self.from_email
            msg["To"] = recipient_email
            
            with smtplib.SMTP(self.host, self.port) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.send_message(msg)
                
            return True, "Email successfully sent via SMTP."
        except Exception as e:
            logger.error(f"Failed to send email via SMTP: {e}")
            return False, f"SMTP Error: {str(e)}"
