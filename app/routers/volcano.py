import math
import secrets
import hmac

from fastapi import APIRouter, Depends, Form, Request, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from app.database import get_db
from app.dependencies import current_user
from app.models import User, Volcano


router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


def get_csrf_token(request):
    if not request.session.get("volcano_csrf"):
        request.session["volcano_csrf"] = secrets.token_urlsafe(32)

    return request.session["volcano_csrf"]


def validate_csrf(request, token):
    expected = request.session.get("volcano_csrf", "")

    return bool(
        expected
        and token
        and hmac.compare_digest(
            expected.encode(),
            token.encode()
        )
    )


def error_response(message, status_code=400):
    return JSONResponse(
        {
            "success": False,
            "message": message
        },
        status_code=status_code
    )


def serialize_volcano(volcano):
    return {
        "id": volcano.id,
        "name": volcano.name,
        "region": volcano.region,
        "lat": volcano.latitude,
        "lon": volcano.longitude,
        "elevation": volcano.altitude
    }


@router.get("/volcanoes")
def volcano_page(
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return RedirectResponse("/login", 303)

    volcanoes = db.query(Volcano).order_by(
        Volcano.name.asc()
    ).all()

    return templates.TemplateResponse(
        request=request,
        name="volcano/index.html",
        context={
            "request": request,
            "user": user,
            "volcanoes": volcanoes,
            "csrf_token": get_csrf_token(request)
        }
    )


@router.get("/api/volcanoes")
def volcano_list(
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )

    volcanoes = db.query(Volcano).order_by(
        Volcano.name.asc()
    ).all()

    return [
        serialize_volcano(volcano)
        for volcano in volcanoes
    ]


@router.post("/volcanoes/create")
def volcano_create(
    request: Request,
    name: str = Form(...),
    region: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    altitude: float = Form(...),
    csrf_token: str = Form(""),
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return error_response("Unauthorized", 401)

    if not validate_csrf(request, csrf_token):
        return error_response("Token CSRF tidak valid.", 403)

    name = name.strip()
    region = region.strip()

    if not 1 <= len(name) <= 150:
        return error_response(
            "Nama gunung wajib diisi, maksimal 150 karakter."
        )

    if not 1 <= len(region) <= 150:
        return error_response(
            "Wilayah wajib diisi, maksimal 150 karakter."
        )

    if not all(
        math.isfinite(value)
        for value in (latitude, longitude, altitude)
    ):
        return error_response(
            "Koordinat atau elevasi tidak valid."
        )

    if not -10 <= latitude <= 10:
        return error_response(
            "Latitude harus berada antara -10 dan 10."
        )

    if not 95 <= longitude <= 145:
        return error_response(
            "Longitude harus berada antara 95 dan 145."
        )

    if altitude < 0:
        return error_response(
            "Elevasi tidak boleh negatif."
        )

    existing = db.query(Volcano).filter_by(
        name=name
    ).first()

    if existing:
        return error_response(
            "Nama gunung sudah terdaftar.", 409
        )

    volcano = Volcano(
        name=name,
        region=region,
        latitude=latitude,
        longitude=longitude,
        altitude=altitude
    )

    try:
        db.add(volcano)
        db.commit()
        db.refresh(volcano)

    except IntegrityError:
        db.rollback()

        return error_response(
            "Gunung gagal ditambahkan atau sudah terdaftar.",
            409
        )

    return JSONResponse(
        {
            "success": True,
            "message": "Gunung berhasil ditambahkan.",
            "volcano": serialize_volcano(volcano)
        },
        status_code=201
    )


@router.post("/volcanoes/{volcano_id}/delete")
def volcano_delete(
    volcano_id: int,
    request: Request,
    csrf_token: str = Form(""),
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return error_response("Unauthorized", 401)

    if not validate_csrf(request, csrf_token):
        return error_response("Token CSRF tidak valid.", 403)

    volcano = db.get(Volcano, volcano_id)

    if not volcano:
        return error_response(
            "Gunung tidak ditemukan.", 404
        )

    name = volcano.name

    try:
        db.delete(volcano)
        db.commit()

    except IntegrityError:
        db.rollback()

        return error_response(
            "Gunung gagal dihapus.", 409
        )

    return JSONResponse({
        "success": True,
        "message": f"Gunung {name} berhasil dihapus."
    })
