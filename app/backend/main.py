import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

import auth
import models as cv_models
import rag
from database import User, Scan, ChatMessage, Conversation, init_db, get_db

UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Skin Scan API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def startup():
    init_db()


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

    row = Scan(user_id=user.id, image_path=str(dest), result=result)
    db.add(row)
    db.commit()
    db.refresh(row)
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
