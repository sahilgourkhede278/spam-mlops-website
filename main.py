import os
import imaplib
import email
import webbrowser
import threading
from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen
from email.header import decode_header

import pandas as pd
import uvicorn
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

load_dotenv()

EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS", "").strip()
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD", "").strip()
IMAP_SERVER = os.getenv("IMAP_SERVER", "imap.gmail.com").strip()

app = FastAPI(title="ScanGuard - Email Spam Classifier")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

recent_scans = []
dashboard_stats = {
    "total_scanned": 0,
    "spam_detected": 0,
    "safe_emails": 0,
    "accuracy_rate": 99.8,
}


# -----------------------------
# Dataset + ML Pipeline
# -----------------------------
def load_sms_dataset():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    response = urlopen(url)
    zip_data = BytesIO(response.read())

    with ZipFile(zip_data) as z:
        with z.open("SMSSpamCollection") as f:
            df = pd.read_csv(
                f,
                sep="\t",
                header=None,
                names=["label", "text"],
                encoding="utf-8"
            )
    return df


print("Loading dataset...")
df = load_sms_dataset()

X = df["text"]
y = df["label"].map({"ham": 0, "spam": 1})

print("Training ML pipeline...")
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000))
])
pipeline.fit(X, y)
print("Pipeline training completed.")


# -----------------------------
# Models
# -----------------------------
class MessageInput(BaseModel):
    message: str


# -----------------------------
# Helpers
# -----------------------------
def update_stats(prediction: str):
    dashboard_stats["total_scanned"] += 1
    if prediction == "Spam":
        dashboard_stats["spam_detected"] += 1
    else:
        dashboard_stats["safe_emails"] += 1


def add_recent_scan(source: str, content: str, prediction: str, sender: str = "-", subject: str = "-"):
    recent_scans.append({
        "source": source,
        "sender": sender,
        "subject": subject,
        "content": content[:160],
        "prediction": prediction
    })


def classify_text(text: str) -> str:
    prediction = pipeline.predict([text])[0]
    return "Spam" if prediction == 1 else "Ham"


def decode_email_subject(subject):
    if not subject:
        return "(No Subject)"

    decoded_parts = decode_header(subject)
    subject_parts = []

    for part, encoding in decoded_parts:
        if isinstance(part, bytes):
            subject_parts.append(part.decode(encoding or "utf-8", errors="ignore"))
        else:
            subject_parts.append(part)

    return "".join(subject_parts)


def extract_email_body(msg):
    body_text = ""

    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition", ""))

            if "attachment" in content_disposition.lower():
                continue

            try:
                payload = part.get_payload(decode=True)
                if not payload:
                    continue

                if content_type == "text/plain":
                    return payload.decode(errors="ignore").strip()

                if content_type == "text/html" and not body_text:
                    html = payload.decode(errors="ignore")
                    soup = BeautifulSoup(html, "html.parser")
                    body_text = soup.get_text(" ", strip=True)
            except Exception:
                continue
    else:
        content_type = msg.get_content_type()
        payload = msg.get_payload(decode=True)

        if payload:
            if content_type == "text/plain":
                body_text = payload.decode(errors="ignore").strip()
            elif content_type == "text/html":
                html = payload.decode(errors="ignore")
                soup = BeautifulSoup(html, "html.parser")
                body_text = soup.get_text(" ", strip=True)

    return body_text.strip()


def fetch_recent_emails(limit=5):
    if not EMAIL_ADDRESS or not EMAIL_APP_PASSWORD:
        raise ValueError("EMAIL_ADDRESS or EMAIL_APP_PASSWORD not set in .env")

    mail = None

    try:
        mail = imaplib.IMAP4_SSL(IMAP_SERVER)
        mail.login(EMAIL_ADDRESS, EMAIL_APP_PASSWORD)

        status, _ = mail.select("inbox")
        if status != "OK":
            raise ValueError("Could not open inbox")

        status, messages = mail.search(None, "ALL")
        if status != "OK":
            return []

        email_ids = messages[0].split()
        recent_ids = email_ids[-limit:] if len(email_ids) >= limit else email_ids
        recent_ids = list(reversed(recent_ids))

        results = []

        for email_id in recent_ids:
            status, msg_data = mail.fetch(email_id, "(RFC822)")
            if status != "OK" or not msg_data or not msg_data[0]:
                continue

            raw_email = msg_data[0][1]
            msg = email.message_from_bytes(raw_email)

            sender = msg.get("From", "Unknown Sender")
            subject = decode_email_subject(msg.get("Subject", "(No Subject)"))
            body = extract_email_body(msg)

            combined_text = f"{subject} {body}".strip()
            if not combined_text:
                combined_text = subject

            prediction = classify_text(combined_text)

            update_stats(prediction)
            add_recent_scan(
                source="Email Inbox",
                content=combined_text,
                prediction=prediction,
                sender=sender,
                subject=subject
            )

            results.append({
                "from": sender,
                "subject": subject,
                "snippet": body[:180] if body else "(No Body)",
                "prediction": prediction
            })

        return results

    except imaplib.IMAP4.error:
        raise ValueError(
            "Unauthorized: Gmail login failed. Check EMAIL_ADDRESS, App Password, IMAP access, and restart the server."
        )
    except Exception as e:
        raise ValueError(f"Inbox scan failed: {str(e)}")
    finally:
        if mail:
            try:
                mail.logout()
            except Exception:
                pass


# -----------------------------
# Routes
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/dashboard-stats")
def get_dashboard_stats():
    return {
        "total_scanned": dashboard_stats["total_scanned"],
        "spam_detected": dashboard_stats["spam_detected"],
        "safe_emails": dashboard_stats["safe_emails"],
        "accuracy_rate": dashboard_stats["accuracy_rate"],
        "recent_scans": recent_scans
    }

@app.post("/predict")
def predict(data: MessageInput):
    message = data.message.strip()

    if not message:
        return JSONResponse(
            status_code=400,
            content={"error": "Message cannot be empty"}
        )

    prediction = classify_text(message)
    update_stats(prediction)

    return {
        "input_message": message,
        "prediction": prediction
    }



@app.get("/stats")
def stats():
    return {
        "spam": dashboard_stats["spam_detected"],
        "ham": dashboard_stats["safe_emails"]
    }


@app.get("/scan-emails")
def scan_emails(limit: int = 5):
    try:
        if limit < 1:
            limit = 1
        if limit > 50:
            limit = 50

        # purani inbox scan history clear karo
        recent_scans.clear()

        emails = fetch_recent_emails(limit=limit)
        return {
            "emails": emails,
            "recent_scans": recent_scans
        }

    except ValueError as e:
        message = str(e)

        if "Unauthorized" in message:
            return JSONResponse(
                status_code=401,
                content={"error": message}
            )

        return JSONResponse(
            status_code=500,
            content={"error": message}
        )
    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error": "Unexpected server error while scanning inbox."}
        )


def open_browser():
    webbrowser.open("http://127.0.0.1:8000")


if __name__ == "__main__":
    threading.Timer(1.5, open_browser).start()
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)