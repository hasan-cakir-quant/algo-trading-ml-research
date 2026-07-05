"""Send HTML notification emails through Gmail's SMTP server.

Security note:
    ``gmail_user`` / ``app_password`` are intentionally left blank. Supply your
    own Gmail address and a Gmail *App Password* at runtime -- ideally from
    environment variables (e.g. ``os.environ["GMAIL_USER"]``) rather than
    hard-coding them -- and never commit real credentials to the repository.
"""

import smtplib
from email.message import EmailMessage
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def send_gmail(to_email, subject, body):
    """Send an HTML email via Gmail SMTP-over-SSL.

    Args:
        to_email (str): Recipient address.
        subject (str): Email subject line.
        body (str): HTML body content.
    """
    # Fill these in at runtime (see the security note in the module docstring).
    gmail_user = ""
    app_password = ""

    msg = MIMEMultipart("alternative")
    msg["From"] = gmail_user
    msg["To"] = to_email
    msg["Subject"] = subject
    # Add HTML part
    html_part = MIMEText(body, "html")
    msg.attach(html_part)

    # Gmail uses SMTP over SSL on port 465
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(gmail_user, app_password)
        smtp.send_message(msg)
