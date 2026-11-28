import re

from getpass import getpass
from email_validator import validate_email, EmailNotValidError
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError

from app.database import Base, SessionLocal, engine
from app.models import User
from app.services.auth import hash_password


def main():
    Base.metadata.create_all(bind=engine)

    print("=" * 50)
    print("VADiS - CREATE ADMIN ACCOUNT")
    print("=" * 50)

    full_name = input("Nama Lengkap: ").strip()
    email = input("Email       : ").strip().lower()
    username = input("Username    : ").strip().lower()
    password = getpass("Password    : ")
    confirmation = getpass("Konfirmasi  : ")

    if not 1 <= len(full_name) <= 150:
        raise SystemExit(
            "[FAIL] Nama lengkap wajib diisi, maksimal 150 karakter."
        )

    try:
        email = validate_email(
            email,
            check_deliverability=False
        ).normalized.lower()

    except EmailNotValidError:
        raise SystemExit("[FAIL] Format email tidak valid.")

    if len(email) > 255:
        raise SystemExit("[FAIL] Email maksimal 255 karakter.")

    if not re.fullmatch(r"[a-z0-9_.-]{3,50}", username):
        raise SystemExit(
            "[FAIL] Username harus 3–50 karakter."
        )

    if not 8 <= len(password) <= 128:
        raise SystemExit(
            "[FAIL] Password harus 8–128 karakter."
        )

    if password != confirmation:
        raise SystemExit(
            "[FAIL] Konfirmasi password tidak sesuai."
        )

    with SessionLocal() as db:
        existing_user = db.query(User).filter(
            or_(
                func.lower(User.username) == username,
                func.lower(User.email) == email
            )
        ).first()

        if existing_user:
            raise SystemExit(
                "[FAIL] Username atau email sudah terdaftar."
            )

        user = User(
            full_name=full_name,
            email=email,
            username=username,
            password_hash=hash_password(password),
            role="admin",
            is_active=True
        )

        try:
            db.add(user)
            db.commit()
            db.refresh(user)

        except IntegrityError:
            db.rollback()
            raise SystemExit(
                "[FAIL] Username atau email sudah terdaftar."
            )

        print("\n" + "=" * 50)
        print("[PASS] Admin berhasil dibuat")
        print(f"ID       : {user.id}")
        print(f"Nama     : {user.full_name}")
        print(f"Username : {user.username}")
        print(f"Email    : {user.email}")
        print(f"Role     : {user.role}")
        print(f"Aktif    : {user.is_active}")
        print("=" * 50)


if __name__ == "__main__":
    main()