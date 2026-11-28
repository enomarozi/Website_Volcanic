from datetime import datetime

from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    CheckConstraint
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Volcano(Base):
    __tablename__ = "volcanoes"

    __table_args__ = (
        CheckConstraint(
            "latitude >= -10 AND latitude <= 10",
            name="chk_volcano_latitude"
        ),
        CheckConstraint(
            "longitude >= 95 AND longitude <= 145",
            name="chk_volcano_longitude"
        ),
        CheckConstraint(
            "altitude >= 0",
            name="chk_volcano_altitude"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )

    name: Mapped[str] = mapped_column(
        String(150, collation="NOCASE"),
        unique=True,
        index=True,
        nullable=False
    )

    region: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default=""
    )

    latitude: Mapped[float] = mapped_column(
        Float, nullable=False
    )

    longitude: Mapped[float] = mapped_column(
        Float, nullable=False
    )

    altitude: Mapped[float] = mapped_column(
        Float, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )
