import re
import secrets
import hmac

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from email_validator import validate_email, EmailNotValidError

from app.database import get_db
from app.models import User
from app.services.auth import hash_password, verify_password


router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("/login")
async def login_page(request: Request):
    if request.session.get("user_id"):
        return RedirectResponse("/dashboard", 303)

    success = request.session.pop("registration_success", None)

    return templates.TemplateResponse(
        request=request,
        name="auth/login.html",
        context={
            "request": request,
            "success": success
        }
    )


@router.post("/login")
def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    username = username.strip()

    user = db.query(User).filter(
        User.username == username
    ).first()

    if (
        not user
        or not user.is_active
        or not verify_password(password, user.password_hash)
    ):
        return templates.TemplateResponse(
            request=request,
            name="auth/login.html",
            context={
                "request": request,
                "error": "Username atau password salah.",
                "username": username
            },
            status_code=401
        )

    request.session.clear()
    request.session["user_id"] = user.id
    request.session["username"] = user.username
    request.session["role"] = user.role

    return RedirectResponse("/dashboard", 303)


def registration_response(
    request: Request,
    error: str | None = None,
    values: dict | None = None,
    status_code: int = 200
):
    if not request.session.get("registration_csrf"):
        request.session["registration_csrf"] = (
            secrets.token_urlsafe(32)
        )

    return templates.TemplateResponse(
        request=request,
        name="auth/register.html",
        context={
            "request": request,
            "error": error,
            "values": values or {},
            "csrf_token": request.session["registration_csrf"]
        },
        status_code=status_code
    )


@router.get("/register")
async def register_page(request: Request):
    if request.session.get("user_id"):
        return RedirectResponse("/dashboard", 303)

    return registration_response(request)


@router.post("/register")
def register(
    request: Request,
    full_name: str = Form(...),
    email: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    csrf_token: str = Form(""),
    db: Session = Depends(get_db)
):
    if request.session.get("user_id"):
        return RedirectResponse("/dashboard", 303)

    full_name = full_name.strip()
    email = email.strip().lower()
    username = username.strip().lower()

    values = {
        "full_name": full_name,
        "email": email,
        "username": username
    }

    def fail(message, status_code=400):
        return registration_response(
            request=request,
            error=message,
            values=values,
            status_code=status_code
        )

    expected_token = request.session.get(
        "registration_csrf", ""
    )

    if (
        not expected_token
        or not csrf_token
        or not hmac.compare_digest(
            expected_token.encode(),
            csrf_token.encode()
        )
    ):
        return fail(
            "Sesi registrasi tidak valid. Muat ulang halaman.",
            403
        )

    if not 1 <= len(full_name) <= 150:
        return fail(
            "Nama lengkap wajib diisi, maksimal 150 karakter."
        )

    if len(email) > 255:
        return fail("Email maksimal 255 karakter.")

    try:
        email = validate_email(
            email,
            check_deliverability=False
        ).normalized.lower()

        values["email"] = email

    except EmailNotValidError:
        return fail("Format email tidak valid.")

    if len(email) > 255:
        return fail("Email maksimal 255 karakter.")

    if not re.fullmatch(r"[a-z0-9_.-]{3,50}", username):
        return fail(
            "Username harus 3–50 karakter dan hanya boleh "
            "mengandung huruf, angka, titik, underscore, "
            "atau tanda hubung."
        )

    if not 8 <= len(password) <= 128:
        return fail(
            "Password harus terdiri dari 8–128 karakter."
        )

    if password != confirm_password:
        return fail("Konfirmasi password tidak sesuai.")

    existing_user = db.query(User).filter(
        or_(
            func.lower(User.username) == username,
            func.lower(User.email) == email
        )
    ).first()

    if existing_user:
        return fail(
            "Username atau email sudah terdaftar.",
            409
        )

    user = User(
        full_name=full_name,
        email=email,
        username=username,
        password_hash=hash_password(password),
        role="user",
        is_active=True
    )

    try:
        db.add(user)
        db.commit()

    except IntegrityError:
        db.rollback()

        return fail(
            "Username atau email sudah terdaftar.",
            409
        )

    request.session.pop("registration_csrf", None)

    request.session["registration_success"] = (
        "Registrasi berhasil. Silakan login menggunakan akun Anda."
    )

    return RedirectResponse("/login", 303)


@router.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", 303)