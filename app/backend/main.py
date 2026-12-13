import logging
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Depends, HTTPException, Request, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
from sqlalchemy.orm import Session

import auth
import models as cv_models
import rag
import routine as routine_engine
from database import User, Scan, ChatMessage, Conversation, Notification, init_db, get_db
from products import CONCERN_LABELS_FR

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from mlops.monitoring import load_recent_scan_confidences, retrain_decision  # noqa: E402

logger = logging.getLogger("uvicorn.error")

UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Skin Scan API")

# CORS only matters for the web preview (the native phone app isn't bound by it).
# Default covers Expo's local web dev ports; add more via ALLOWED_ORIGINS in .env
# (comma-separated) if you serve the web build from somewhere else.
_DEFAULT_ORIGINS = [f"http://localhost:{p}" for p in (8000, 8081, 8082, 8011, 8012, 19006)]
_origins_env = os.environ.get("ALLOWED_ORIGINS")
ALLOWED_ORIGINS = [o.strip() for o in _origins_env.split(",")] if _origins_env else _DEFAULT_ORIGINS
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])

REQUEST_COUNT = Counter("http_requests_total", "Total HTTP requests", ["method", "path", "status"])
REQUEST_LATENCY = Histogram("http_request_duration_seconds", "Request latency in seconds", ["method", "path"])


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    # labeled by route template (e.g. "/scan/{scan_id}"), never the resolved
    # URL, so a caller can't inflate the number of label series by varying ids
    route = request.scope.get("route")
    path = route.path if route is not None else "unmatched"
    REQUEST_COUNT.labels(request.method, path, response.status_code).inc()
    REQUEST_LATENCY.labels(request.method, path).observe(time.time() - start)
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/monitoring")
def monitoring():
    confidences = load_recent_scan_confidences()
    decision = retrain_decision()
    return {
        "n_scans_considered": len(confidences),
        "mean_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
        "retrain_needed": decision["retrain_needed"],
        "reasons": decision["reasons"],
    }


STATIC_DIR = Path(__file__).parent.parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
def startup():
    init_db()
    if not os.environ.get("SKINAPP_SECRET"):
        logger.warning(
            "SKINAPP_SECRET is not set - using the built-in dev secret from auth.py. "
            "Set a real SKINAPP_SECRET in app/backend/.env before this is reachable "
            "by anyone outside your own machine."
        )


class RegisterIn(BaseModel):
    email: str
    password: str
    display_name: str


class LoginIn(BaseModel):
    email: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    display_name: str


class ChatIn(BaseModel):
    message: str
    scan_id: int | None = None
    conversation_id: int | None = None


class ProfileIn(BaseModel):
    display_name: str | None = None
    age: int | None = None
    weight_kg: float | None = None
    skin_type: str | None = None


class RoutineIn(BaseModel):
    scan_id: int | None = None
    budget_tnd: float | None = None
    max_products: int | None = None


@app.post("/auth/register", response_model=TokenOut)
def register(payload: RegisterIn, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(400, "Un compte existe déjà avec cet email.")
    user = User(email=payload.email, password_hash=auth.hash_password(payload.password), display_name=payload.display_name)
    db.add(user)
    db.commit()
    db.refresh(user)
    return TokenOut(access_token=auth.create_token(user.id), display_name=user.display_name)


@app.post("/auth/login", response_model=TokenOut)
def login(payload: LoginIn, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not auth.verify_password(payload.password, user.password_hash):
        raise HTTPException(401, "Email ou mot de passe incorrect.")
    return TokenOut(access_token=auth.create_token(user.id), display_name=user.display_name)


@app.get("/me")
def me(user: User = Depends(auth.get_current_user)):
    return {
        "email": user.email,
        "display_name": user.display_name,
        "age": user.age,
        "weight_kg": user.weight_kg,
        "skin_type": user.skin_type,
    }


@app.patch("/me")
def update_me(payload: ProfileIn, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    if payload.display_name is not None:
        user.display_name = payload.display_name
    if payload.age is not None:
        user.age = payload.age
    if payload.weight_kg is not None:
        user.weight_kg = payload.weight_kg
    if payload.skin_type is not None:
        user.skin_type = payload.skin_type
    db.commit()
    return {
        "email": user.email,
        "display_name": user.display_name,
        "age": user.age,
        "weight_kg": user.weight_kg,
        "skin_type": user.skin_type,
    }


def _notify_new_concerns(db: Session, user: User, scan_row: Scan, result: list, previous_result: list | None):
    """Creates one notification per concern that is detected now but wasn't
    in the user's previous scan (every detected concern counts as "new" on
    a first scan), explaining the issue and pointing at the suggested routine."""
    previously_detected = {c["id"] for c in (previous_result or []) if c.get("detected")}
    for concern in result:
        if not concern.get("detected") or concern["id"] in previously_detected:
            continue
        label = CONCERN_LABELS_FR.get(concern["id"], concern["id"])
        severity = round(concern["confidence"] * 100)
        care = rag.CONCERNS.get(concern["id"], {}).get("care_general", "")
        care_snippet = (care[:140] + "…") if len(care) > 140 else care
        message = f"{label} détecté ({severity}%). {care_snippet} Une routine a été préparée pour vous."
        db.add(Notification(user_id=user.id, scan_id=scan_row.id, concern_id=concern["id"], severity=severity, message=message))
    db.commit()


@app.post("/scan")
def scan(file: UploadFile = File(...), user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    ext = Path(file.filename or "photo.jpg").suffix or ".jpg"
    dest = UPLOAD_DIR / f"{user.id}_{uuid.uuid4().hex}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = cv_models.analyze(str(dest))
    except Exception as e:
        raise HTTPException(500, f"Échec de l'analyse: {e}")

    previous = db.query(Scan).filter(Scan.user_id == user.id).order_by(Scan.created_at.desc()).first()
    previous_result = previous.result if previous else None

    row = Scan(user_id=user.id, image_path=str(dest), result=result)
    db.add(row)
    db.commit()
    db.refresh(row)

    _notify_new_concerns(db, user, row, result, previous_result)

    return {"scan_id": row.id, "result": result}


@app.post("/scan/{scan_id}/open-chat")
def open_chat_for_scan(scan_id: int, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    """Starts a conversation seeded with Sasha's proactive follow-up questions,
    so the chat fills gaps the scan alone can't see before giving advice."""
    row = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not row:
        raise HTTPException(404, "Scan introuvable.")

    conv = Conversation(user_id=user.id, title="Discussion sur votre scan")
    db.add(conv)
    db.commit()
    db.refresh(conv)

    question = rag.opening_questions(row.result) or (
        f"Bonjour, je suis {rag.ASSISTANT_NAME}. Dites-moi ce que vous aimeriez comprendre sur votre scan."
    )
    db.add(ChatMessage(user_id=user.id, conversation_id=conv.id, scan_id=scan_id, role="assistant", content=question))
    db.commit()
    return {"conversation_id": conv.id, "reply": question, "assistant_name": rag.ASSISTANT_NAME}


@app.get("/scan/{scan_id}")
def get_scan(scan_id: int, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    row = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not row:
        raise HTTPException(404, "Scan introuvable.")
    return {"scan_id": row.id, "result": row.result, "created_at": row.created_at}


@app.get("/scans")
def list_scans(user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    rows = db.query(Scan).filter(Scan.user_id == user.id).order_by(Scan.created_at.desc()).all()
    return [{"scan_id": r.id, "result": r.result, "created_at": r.created_at} for r in rows]


def _concern_scores(result: list) -> list[dict]:
    """Severity (0-100) is the model's own confidence when detected, or its
    best near-miss score otherwise - never a fabricated number."""
    scores = []
    for c in result:
        severity = round((c["confidence"] if c["detected"] else c.get("near_miss", 0.0)) * 100)
        scores.append({"id": c["id"], "label": CONCERN_LABELS_FR.get(c["id"], c["id"]), "severity": severity, "detected": c["detected"]})
    return scores


def _concern_analysis(result: list) -> list[dict]:
    """Per-detected-concern explanation (symptoms/causes/care) pulled from
    the same knowledge base rag.py uses for the chatbot - nothing generated
    for this screen, so the analysis never says more than the KB knows."""
    items = []
    for c in result:
        if not c.get("detected"):
            continue
        kb = rag.CONCERNS.get(c["id"], {})
        items.append({
            "id": c["id"],
            "label": CONCERN_LABELS_FR.get(c["id"], c["id"]),
            "severity": round(c["confidence"] * 100),
            "symptoms": kb.get("symptoms", ""),
            "causes": kb.get("causes", ""),
            "care_general": kb.get("care_general", ""),
        })
    return items


@app.get("/dashboard")
def dashboard(user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    scans = db.query(Scan).filter(Scan.user_id == user.id).order_by(Scan.created_at.desc()).limit(8).all()
    if not scans:
        return {"has_scan": False}

    latest = scans[0]
    concern_scores = _concern_scores(latest.result)
    health_score = round(100 - sum(s["severity"] for s in concern_scores) / len(concern_scores)) if concern_scores else 100
    radar = [{"id": s["id"], "label": s["label"], "clarity": 100 - s["severity"]} for s in concern_scores]

    history = []
    for s in reversed(scans):
        scores = _concern_scores(s.result)
        avg = sum(x["severity"] for x in scores) / len(scores) if scores else 0
        history.append({"created_at": s.created_at, "health_score": round(100 - avg)})

    return {
        "has_scan": True,
        "last_scan_at": latest.created_at,
        "health_score": health_score,
        "concern_scores": concern_scores,
        "radar": radar,
        "history": history,
        "analysis": _concern_analysis(latest.result),
        "routine": routine_engine.build_routine(latest.result),
    }


@app.post("/routine")
def recompute_routine(payload: RoutineIn, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    query = db.query(Scan).filter(Scan.user_id == user.id)
    row = query.filter(Scan.id == payload.scan_id).first() if payload.scan_id else query.order_by(Scan.created_at.desc()).first()
    if not row:
        raise HTTPException(404, "Aucun scan disponible pour générer une routine.")
    return routine_engine.build_routine(row.result, budget_tnd=payload.budget_tnd, max_products=payload.max_products)


@app.get("/notifications")
def list_notifications(user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    rows = db.query(Notification).filter(Notification.user_id == user.id).order_by(Notification.created_at.desc()).all()
    return {
        "unread_count": sum(1 for r in rows if not r.read),
        "notifications": [
            {"id": r.id, "scan_id": r.scan_id, "concern_id": r.concern_id, "severity": r.severity,
             "message": r.message, "created_at": r.created_at, "read": r.read}
            for r in rows
        ],
    }


@app.post("/notifications/{notification_id}/read")
def mark_notification_read(notification_id: int, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    row = db.query(Notification).filter(Notification.id == notification_id, Notification.user_id == user.id).first()
    if not row:
        raise HTTPException(404, "Notification introuvable.")
    row.read = True
    db.commit()
    return {"ok": True}


def _auto_title(message: str) -> str:
    text = message.strip().replace("\n", " ")
    return (text[:40] + "…") if len(text) > 40 else (text or "Nouvelle discussion")


@app.get("/conversations")
def list_conversations(user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    rows = db.query(Conversation).filter(Conversation.user_id == user.id).order_by(Conversation.created_at.desc()).all()
    return [{"id": c.id, "title": c.title, "created_at": c.created_at} for c in rows]


@app.post("/conversations")
def create_conversation(user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    conv = Conversation(user_id=user.id, title="Nouvelle discussion")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return {"id": conv.id, "title": conv.title, "created_at": conv.created_at}


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: int, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    conv = db.query(Conversation).filter(Conversation.id == conversation_id, Conversation.user_id == user.id).first()
    if not conv:
        raise HTTPException(404, "Discussion introuvable.")
    db.query(ChatMessage).filter(ChatMessage.conversation_id == conversation_id).delete()
    db.delete(conv)
    db.commit()
    return {"ok": True}


@app.post("/chat")
def chat(payload: ChatIn, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    scan_concerns = None
    if payload.scan_id is not None:
        row = db.query(Scan).filter(Scan.id == payload.scan_id, Scan.user_id == user.id).first()
        if row:
            scan_concerns = row.result

    conversation_id = payload.conversation_id
    if conversation_id is None:
        conv = Conversation(user_id=user.id, title=_auto_title(payload.message))
        db.add(conv)
        db.commit()
        db.refresh(conv)
        conversation_id = conv.id
    else:
        has_messages = db.query(ChatMessage).filter(ChatMessage.conversation_id == conversation_id).first() is not None
        if not has_messages:
            db.query(Conversation).filter(
                Conversation.id == conversation_id, Conversation.user_id == user.id
            ).update({"title": _auto_title(payload.message)})
            db.commit()

    # The mobile app resends the same scan_id on every message of a chat
    # opened from a scan, not just the first reply - without this, a later,
    # unrelated message (e.g. "j'ai la peau grasse") would keep re-pulling in
    # every concern the scan ever detected (e.g. wrinkles), regardless of
    # what the user is actually asking about in that turn.
    if scan_concerns is not None:
        prior_user_messages = db.query(ChatMessage).filter(
            ChatMessage.conversation_id == conversation_id, ChatMessage.role == "user"
        ).count()
        if prior_user_messages > 0:
            scan_concerns = None

    profile = {"age": user.age, "weight_kg": user.weight_kg, "skin_type": user.skin_type}
    reply = rag.answer(payload.message, scan_concerns, profile)

    db.add(ChatMessage(user_id=user.id, conversation_id=conversation_id, scan_id=payload.scan_id, role="user", content=payload.message))
    db.add(ChatMessage(user_id=user.id, conversation_id=conversation_id, scan_id=payload.scan_id, role="assistant", content=reply))
    db.commit()
    return {"reply": reply, "conversation_id": conversation_id, "assistant_name": rag.ASSISTANT_NAME}


@app.get("/chat/history")
def chat_history(conversation_id: int, user: User = Depends(auth.get_current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.user_id == user.id, ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )
    return [{"role": r.role, "content": r.content, "created_at": r.created_at} for r in rows]


@app.get("/assistant-info")
def assistant_info():
    return {"name": rag.ASSISTANT_NAME}


@app.get("/concerns-scope")
def concerns_scope():
    """Lets the frontend render honest confidence/status badges without hardcoding them."""
    return {cid: {"label_fr": e["label_fr"], "status": e["status"]} for cid, e in rag.CONCERNS.items()}
