
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from uuid import uuid4
from urllib.parse import urlencode
import os
import re
import json
import csv
import math
import shutil
import io

from datetime import datetime
from fastapi import APIRouter, Request, Form, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import current_user
from app.models import User, MeteorologyDataset, Simulation, SimulationResult
from app.schemas.simulation import SimulationConfig
from app.services.meteorology import MeteorologyService
from app.services.surface_meteorology import SurfaceMeteorologyService
from app.services.turbulence import TurbulenceService
from app.services.particle_simulation import ParticleSimulationService
from app.services.particle import ParticleService
from app.services.eruption import EruptionService
from app.services.deposition import DepositionService
from app.services.dispersion import DispersionService
from app.services.geojson import GeoJSONService
from app.services.concentration import ConcentrationService
from app.services.simulation import SimulationService
from app.services.mass_balance import MassBalanceService
from app.services.landcover import LandCoverService
from app.services.terrain_service import TerrainService
from app.services.noaa_source import acquire_noaa_dataset, SOURCE_CONFIG
from app.services.imerg_source import IMERGSource
from app.services.precipitation import IMERGPrecipitationService


router = APIRouter()

ACQUIRE_JOBS_DIR = Path(__file__).resolve().parents[2] / "data" / "meteorology" / ".acquire_jobs"
ACQUIRE_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="noaa-acquire")
ACQUIRE_LOCK = Lock()


def _job_file(job_id):
    return ACQUIRE_JOBS_DIR / f"{job_id}.json"


def _job_write(job_id, **updates):
    ACQUIRE_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    with ACQUIRE_LOCK:
        path = _job_file(job_id)
        state = json.loads(path.read_text()) if path.exists() else {}
        state.update(updates)
        temp = path.with_name(f"{job_id}.{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(state, default=str), encoding="utf-8")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return state


def _job_read(job_id):
    try:
        return json.loads(_job_file(job_id).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _acquire_worker(job_id, params, user_id, session_factory):
    db = session_factory()
    try:
        _job_write(job_id, status="running", stage="starting", percent=0)
        def on_progress(event):
            fraction = float(event.get("fraction", 0))
            _job_write(
                job_id, stage=event.get("stage"), kind=event.get("kind"),
                forecast_hour=event.get("forecast_hour"),
                percent=min(90, round(fraction * 90, 1)),
                bytes_received=event.get("bytes_received", 0),
                bytes_total=event.get("bytes_total", 0),
            )
        acquired = acquire_noaa_dataset(
            params["source"], params["valid_date"], params["forecast_hour"],
            params["latitude"], params["longitude"], user_id,
            duration_hours=params["duration_hours"],
            progress_callback=on_progress,
        )
        _job_write(job_id, stage="validating", percent=92)
        from app.services.netcdf_upload import inspect_netcdf
        upper = inspect_netcdf(BASE_DIR / acquired["paths"]["upper"], "upper_air")
        instant = inspect_netcdf(BASE_DIR / acquired["paths"]["instant"], "surface")
        accum = inspect_netcdf(BASE_DIR / acquired["paths"]["accum"], "surface")
        _job_write(job_id, stage="saving", percent=97)
        dataset = MeteorologyDataset(
            name=acquired["name"],
            description=(
                f"Sumber NOAA {acquired['source']}; cycle {acquired['cycle']}; "
                f"forecast f{params['forecast_hour']:03d}–"
                f"f{acquired['forecast_end_hour']:03d}; "
                f"durasi {params['duration_hours']} jam."
            ),
            upper_air_path=acquired["paths"]["upper"],
            surface_instant_path=acquired["paths"]["instant"],
            surface_accum_path=acquired["paths"]["accum"],
            start_time=upper.get("start_time"),
            end_time=upper.get("end_time"),
            time_count=upper.get("time_count"),
            interval_hours=upper.get("interval_hours"),
            variables=json.dumps(sorted(set(
                upper.get("variables", []) + instant.get("variables", []) + accum.get("variables", [])
            ))),
            status="valid", uploaded_by=user_id,
        )
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
        query = urlencode({
            "downloaded": 1, "volcano": params["volcano"],
            "latitude": params["latitude"], "longitude": params["longitude"],
            "altitude": params["altitude"],
        })
        _job_write(
            job_id, status="completed", stage="completed", percent=100,
            dataset_id=dataset.id, redirect_url="/meteorology/config?" + query,
        )
    except Exception as exc:
        db.rollback()
        _job_write(job_id, status="failed", stage="failed", error=str(exc))
    finally:
        db.close()


@router.post("/meteorology/acquire/start")
async def meteorology_acquire_start(
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")
    form = await request.form()
    try:
        params = {
            "source": str(form.get("source") or "").strip().upper(),
            "valid_date": str(form.get("valid_date") or ""),
            "forecast_hour": int(form.get("forecast_hour") or 0),
            "latitude": float(form.get("latitude")),
            "longitude": float(form.get("longitude")),
            "duration_hours": int(form.get("duration_hours") or 12),
            "volcano": str(form.get("volcano") or ""),
            "altitude": str(form.get("altitude") or ""),
        }
        if params["source"] not in SOURCE_CONFIG:
            raise ValueError("Sumber meteorologi tidak dikenal")
        if not (1 <= params["duration_hours"] <= 72):
            raise ValueError("Durasi harus 1–72 jam")
        if not (math.isfinite(params["latitude"]) and math.isfinite(params["longitude"])):
            raise ValueError("Koordinat tidak valid")
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from sqlalchemy.orm import sessionmaker
    factory = sessionmaker(bind=db.get_bind(), expire_on_commit=False)
    job_id = uuid4().hex
    _job_write(job_id, owner_id=user.id, status="queued", stage="queued", percent=0)
    try:
        ACQUIRE_EXECUTOR.submit(_acquire_worker, job_id, params, user.id, factory)
    except RuntimeError as exc:
        _job_write(job_id, status="failed", error=str(exc))
        raise HTTPException(status_code=503, detail="Worker tidak tersedia") from exc
    return JSONResponse({"job_id": job_id}, status_code=202)


@router.get("/meteorology/acquire/status/{job_id}")
async def meteorology_acquire_status(job_id: str, user: User = Depends(current_user)):
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(status_code=404, detail="Pekerjaan tidak ditemukan")
    state = _job_read(job_id)
    if not state or state.get("owner_id") != user.id:
        raise HTTPException(status_code=404, detail="Pekerjaan tidak ditemukan")
    state.pop("owner_id", None)
    return JSONResponse(state)



def format_significant(value, digits=4):
    if value is None or not isinstance(value, (int, float, str)):
        return "-"
    try:
        value = float(value)
        if not math.isfinite(value):
            return "-"
        if value == 0:
            return "0"
        return f"{value:.{digits}g}"
    except (ValueError, TypeError):
        return "-"


templates = Jinja2Templates(directory="app/templates")
templates.env.filters["sig"] = format_significant
BASE_DIR = Path(__file__).resolve().parents[2]
IMERG_CACHE_DIR = BASE_DIR / "data" / "meteorology" / ".imerg_cache"
BACKEND_VEI = 3
BACKEND_PARTICLE_DENSITY = 2500.0
BACKEND_MER_METHOD = "degruyter"

BACKEND_VENTILATION_RATE = 4000.0
BACKEND_MEAN_PBL_WIND = 7.018
BACKEND_CONVECTIVE_VELOCITY = 2.0
BACKEND_TIMESTEP_FACTOR = 1.0

BACKEND_SCAVENGING_A = 8.4e-5
BACKEND_SCAVENGING_B = 0.79

terrain_service = TerrainService()

landcover_service = LandCoverService(
    data_dir=BASE_DIR / "data" / "landcover" / "ESA_WorldCover_2021",
    terrain=terrain_service,
)


def get_dataset_or_none(db, dataset_id, user):
    dataset = db.get(MeteorologyDataset, dataset_id)
    if not dataset or dataset.status != "valid" or not dataset.upper_air_path:
        return None
    return dataset



def get_simulation_service(
    dataset: MeteorologyDataset,
    config: SimulationConfig
):
    upper_air = BASE_DIR / dataset.upper_air_path
    surface_instant = (
        BASE_DIR / dataset.surface_instant_path
        if dataset.surface_instant_path else None
    )
    surface_accum = (
        BASE_DIR / dataset.surface_accum_path
        if dataset.surface_accum_path else None
    )

    meteorology = MeteorologyService(str(upper_air))
    surface_meteorology = None

    try:
        if surface_instant and surface_accum:
            surface_meteorology = SurfaceMeteorologyService(
                str(surface_instant),
                str(surface_accum)
            )

        turbulence = TurbulenceService(
            ventilation_rate=config.ventilation_rate,
            pbl_wind_speed=config.mean_pbl_wind,
            convective_velocity=config.convective_velocity,
            timestep_factor=config.timestep_factor
        )

        eruption = EruptionService(
            mer_method=config.mer_method
        )

        particle = ParticleService(
            total_particles=config.total_particles,
            particle_density=config.particle_density
        )

        particle_simulation = ParticleSimulationService(
            meteorology,
            turbulence
        )

        deposition = DepositionService(
            rain_a=config.scavenging_a,
            rain_b=config.scavenging_b
        )

        dispersion = DispersionService(
            particle_simulation=particle_simulation,
            meteorology=meteorology,
            deposition=deposition,
            turbulence=turbulence,
            surface_meteorology=surface_meteorology,
            landcover=landcover_service,
            terrain=terrain_service
        )

        dispersion.precipitation_source = config.precipitation_source
        dispersion.precipitation_rate = config.precipitation_rate

        concentration = ConcentrationService()
        geojson = GeoJSONService()

        return SimulationService(
            meteorology=meteorology,
            eruption=eruption,
            particle=particle,
            dispersion=dispersion,
            geojson=geojson,
            concentration=concentration,
            landcover=landcover_service,
            surface_meteorology=surface_meteorology,
            terrain=terrain_service
        )

    except Exception:
        meteorology.close()
        if surface_meteorology:
            surface_meteorology.close()
        raise



def dataset_grid_settings(meteorology, latitude, longitude):
    meteorology.load()

    latitudes = [
        float(x) for x in meteorology.data["latitude"]
    ]
    longitudes = [
        float(x) for x in meteorology.data["longitude"]
    ]

    if len(latitudes) < 2 or len(longitudes) < 2:
        raise ValueError(
            "Dataset meteorologi membutuhkan minimal dua titik "
            "latitude dan longitude."
        )

    source_lat = float(latitude)
    source_lon = float(longitude)

    if not all(math.isfinite(x) for x in (source_lat, source_lon)):
        raise ValueError("Koordinat gunung api tidak valid.")

    lat_min = min(latitudes)
    lat_max = max(latitudes)
    lon_min = min(longitudes)
    lon_max = max(longitudes)

    if not lat_min <= source_lat <= lat_max:
        raise ValueError(
            f"Latitude {source_lat} berada di luar cakupan "
            f"dataset ({lat_min} sampai {lat_max})."
        )

    if not lon_min <= source_lon <= lon_max:
        raise ValueError(
            f"Longitude {source_lon} berada di luar cakupan "
            f"dataset ({lon_min} sampai {lon_max})."
        )

    lat_step = abs(latitudes[1] - latitudes[0])
    lon_step = abs(longitudes[1] - longitudes[0])

    lat_resolution = lat_step * 111320.0
    cos_lat = max(
        abs(math.cos(math.radians(source_lat))),
        1e-8
    )
    lon_resolution = lon_step * 111320.0 * cos_lat

    grid_resolution = (
        lat_resolution + lon_resolution
    ) / 2.0

    north_distance = abs(source_lat - lat_max) * 111320.0
    south_distance = abs(source_lat - lat_min) * 111320.0
    east_distance = abs(source_lon - lon_max) * 111320.0 * cos_lat
    west_distance = abs(source_lon - lon_min) * 111320.0 * cos_lat

    domain_radius = min(
        north_distance,
        south_distance,
        east_distance,
        west_distance
    )

    if domain_radius <= 0:
        raise ValueError(
            "Koordinat berada pada batas dataset meteorologi. "
            "Diperlukan cakupan grid yang lebih luas."
        )

    return {
        "grid_resolution": float(grid_resolution),
        "domain_radius": float(domain_radius),
        "latitude_resolution": float(lat_resolution),
        "longitude_resolution": float(lon_resolution),
        "latitude_min": lat_min,
        "latitude_max": lat_max,
        "longitude_min": lon_min,
        "longitude_max": lon_max
    }


def build_result_display(result, config, dataset, info):
    eruption = result.get("eruption") or {}
    mass = result.get("mass_balance") or {}
    concentration = result.get("concentration") or {}
    deposition = result.get("surface_deposition") or {}
    spatial = result.get("spatial_analysis") or {}
    geojson = result.get("geojson") or {}

    mechanism_mass = (
        mass.get("deposition_mechanism_mass_kg") or {}
    )

    total_mass = float(
        eruption.get("total_mass") or 0.0
    )
    deposited = float(
        mass.get("deposited_mass_kg") or 0.0
    )
    airborne = float(
        mass.get("airborne_mass_kg") or 0.0
    )
    wet = float(
        mechanism_mass.get("wet") or 0.0
    )
    dry = float(
        mechanism_mass.get("dry") or 0.0
    )
    gravitational = float(
        mechanism_mass.get("gravitational") or 0.0
    )

    def percentage(value):
        return (
            round(float(value) / total_mass * 100, 2)
            if total_mass > 0 else 0.0
        )

    column_values = []
    time_series = concentration.get("time_series") or []

    if time_series:
        cells = time_series[-1].get("cells") or []
        columns = {}

        for cell in cells:
            key = (cell.get("i"), cell.get("j"))
            columns.setdefault(
                key,
                {
                    "mass": 0.0,
                    "latitude": float(cell["latitude"])
                }
            )
            columns[key]["mass"] += float(
                cell.get("mass") or 0.0
            )

        earth_radius = 6.371e6
        dlat = float(
            concentration.get("metadata", {}).get("dlat", 0.25)
        )
        dlon = float(
            concentration.get("metadata", {}).get("dlon", 0.25)
        )

        for column in columns.values():
            phi = math.radians(column["latitude"])
            area = (
                earth_radius ** 2 *
                abs(math.cos(phi)) *
                math.radians(dlat) *
                math.radians(dlon)
            )
            if area > 0:
                column_values.append(
                    column["mass"] / area
                )

    peak_loading = (
        max(column_values) if column_values else None
    )
    footprint_km2 = float(
        spatial.get("footprint_km2") or 0.0
    )

    footprint_m2 = footprint_km2 * 1e6

    mean_loading = (
        airborne / footprint_m2
        if math.isfinite(footprint_m2)
        and footprint_m2 > 0.0
        else None
    )

    effective_timestep = float(
        result["config"]["timestep"]
    )
    turbulence_params = (
        result["config"].get("turbulence") or {}
    )

    result["location"] = {
        **(result.get("location") or {}),
        "latitude": config.latitude,
        "longitude": config.longitude,
        "altitude": config.altitude
    }

    result["input"] = {
        **(result.get("input") or {}),
        "volcano": result.get(
            "volcano_name", "Unknown Volcano"
        ),
        "latitude": config.latitude,
        "longitude": config.longitude,
        "altitude": config.altitude,
        "eruption_height": config.eruption_height,
        "eruption_duration": config.eruption_duration,
        "eruption_duration_hours": config.eruption_duration / 3600.0,
        "duration": config.duration,
        "duration_hours": config.duration / 3600.0,
        "timestep": effective_timestep,
        "timestep_source": "M6_LAGRANGIAN",
        "turbulence": turbulence_params,
        "output_interval_minutes": effective_timestep / 60.0,
        "vei": config.vei,
        "total_particles": config.total_particles,
        "particle_density": config.particle_density,
        "precipitation": config.precipitation,
        "precipitation_source": config.precipitation_source,
        "precipitation_source_label": {
            "dataset": f"{dataset.name} — Surface Accumulated",
            "manual": "Manual (mm/jam)",
            "imerg": "NASA GPM IMERG Late Run V07",
            "none": "Tanpa Presipitasi"
        }[config.precipitation_source],
        "precipitation_rate": config.precipitation_rate,
        "grid_resolution": config.grid_resolution,
        "domain_radius": config.domain_radius,
        "mer_method": config.mer_method,
        "time_index": config.time_index,
        "meteorology_dataset": dataset.name
    }

    result["total_erupted_mass"] = total_mass
    result["mer"] = float(
        eruption.get("mer") or 0.0
    )
    result["output_interval_minutes"] = round(
        effective_timestep / 60.0, 2
    )

    result["mass_partition"] = {
        "airborne": percentage(airborne),
        "wet_deposition": percentage(wet),
        "dry_deposition": percentage(dry),
        "gravitational": percentage(gravitational)
    }

    result["mass_closure"] = mass.get(
        "closure_percent"
    )
    result["peak_column_loading"] = peak_loading
    result["mean_column_loading"] = mean_loading

    result["spatial_analysis"] = spatial
    result["plume_length"] = spatial.get(
        "plume_length_km"
    )
    result["plume_width"] = spatial.get(
        "plume_width_km"
    )
    result["affected_area"] = spatial.get(
        "footprint_km2"
    )
    result["mean_wind_speed"] = eruption.get(
        "mean_wind_speed"
    )

    result["mean_u_column"] = eruption.get(
        "mean_u_column"
    )

    result["mean_v_column"] = eruption.get(
        "mean_v_column"
    )

    bearing = eruption.get("wind_bearing_degrees")

    directions = [
        "N", "NNE", "NE", "ENE",
        "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW",
        "W", "WNW", "NW", "NNW"
    ]

    if bearing is not None:
        bearing = float(bearing) % 360.0

        result["azimuth"] = bearing
        result["direction"] = directions[
            int((bearing + 11.25) // 22.5) % 16
        ]
    else:
        result["azimuth"] = None
        result["direction"] = "-"

    result["geojson"] = geojson
    result["concentration"] = concentration
    result["surface_deposition"] = deposition

    simulation_id = result.get("simulation_id")

    result["export_pdf_url"] = (
        f"/reports/{simulation_id}/pdf"
    )
    result["export_kmz_url"] = (
        f"/reports/{simulation_id}/kmz"
    )
    result["export_csv_url"] = (
        f"/reports/{simulation_id}/csv"
    )

    return result


@router.get("/", response_class=HTMLResponse)
async def home(
    request: Request,
    user: User = Depends(current_user)
):
    if not user:
        return RedirectResponse("/login", 303)
    return RedirectResponse("/dashboard", 303)


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return RedirectResponse("/login", 303)

    simulations = db.query(Simulation).filter(
        Simulation.user_id == user.id
    ).order_by(
        Simulation.created_at.desc()
    ).all()

    datasets = db.query(MeteorologyDataset).order_by(
        MeteorologyDataset.created_at.desc()
    ).all()

    total_simulations = len(simulations)
    processing_simulations = sum(
        1 for s in simulations if s.status == "running"
    )
    completed_simulations = sum(
        1 for s in simulations if s.status == "completed"
    )
    failed_simulations = sum(
        1 for s in simulations if s.status == "failed"
    )

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "request": request,
            "user": user,
            "simulations": simulations,
            "datasets": datasets,
            "total_simulations": total_simulations,
            "processing_simulations": processing_simulations,
            "completed_simulations": completed_simulations,
            "failed_simulations": failed_simulations
        }
    )

def load_history_configuration(simulation):
    import math
    from datetime import datetime, timezone

    derived_fields = {
        "start_elapsed_seconds",
        "grid_size",
        "vertical_resolution",
        "timestep",
        "timestep_source",
        "turbulence",
        "release_altitude",
        "dem_elevation",
        "altitude_correction"
    }

    schema_fields = set(SimulationConfig.model_fields)
    required_fields = schema_fields | derived_fields

    required_payload_fields = {
        "schema_version",
        "simulation_id",
        "meteorology_dataset_id",
        "config"
    }

    integer_fields = {
        "time_index",
        "vei",
        "total_particles"
    }

    string_fields = {
        "start_time",
        "mer_method",
        "precipitation_source"
    }

    numeric_fields = (
        schema_fields
        - integer_fields
        - string_fields
        - {"precipitation_rate"}
    )

    database_fields = {
        "latitude",
        "longitude",
        "altitude",
        "eruption_height",
        "eruption_duration",
        "duration",
        "timestep",
        "time_index",
        "start_time",
        "precipitation",
        "total_particles",
        "particle_density",
        "grid_resolution",
        "domain_radius",
        "mer_method",
        "vei"
    }

    def reject_constant(value):
        raise ValueError(
            f"Invalid JSON constant: {value}"
        )

    def reject_duplicates(pairs):
        output = {}

        for key, value in pairs:
            if key in output:
                raise ValueError(
                    f"Duplicate JSON key: {key}"
                )

            output[key] = value

        return output

    def is_numeric(value):
        return (
            type(value) in (int, float)
            and math.isfinite(value)
        )

    def require_numeric(field, value):
        if not is_numeric(value):
            raise ValueError(
                f"Invalid numeric parameter: {field}"
            )

    def require_positive(field, value):
        require_numeric(field, value)

        if value <= 0:
            raise ValueError(
                f"Nonpositive parameter: {field}"
            )

    def require_nonnegative(field, value):
        require_numeric(field, value)

        if value < 0:
            raise ValueError(
                f"Negative parameter: {field}"
            )

    def require_equal(field, actual, expected):
        require_numeric(field, actual)
        require_numeric(field, expected)

        if not math.isclose(
            actual,
            expected,
            rel_tol=1e-10,
            abs_tol=1e-8
        ):
            raise ValueError(
                f"Inconsistent parameter: {field}"
            )

    def normalize_time(value, require_timezone=False):
        if isinstance(value, str):
            value = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )

        if not isinstance(value, datetime):
            raise ValueError("Invalid start time")

        if value.utcoffset() is None:
            if require_timezone:
                raise ValueError(
                    "Start time timezone is required"
                )

            value = value.replace(
                tzinfo=timezone.utc
            )

        return value.astimezone(timezone.utc)

    config_path = (
        BASE_DIR
        / "data"
        / "simulations"
        / str(simulation.id)
        / "config.json"
    )

    try:
        payload = json.loads(
            config_path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicates
        )

        if not isinstance(payload, dict):
            raise ValueError(
                "Invalid configuration payload"
            )

        if set(payload) != required_payload_fields:
            raise ValueError(
                "Invalid configuration payload fields"
            )

        if (
            type(payload["schema_version"]) is not int
            or payload["schema_version"] != 1
        ):
            raise ValueError(
                "Unsupported configuration schema"
            )

        if (
            type(payload["simulation_id"]) is not int
            or payload["simulation_id"] != simulation.id
        ):
            raise ValueError(
                "Simulation identity mismatch"
            )

        if (
            type(payload["meteorology_dataset_id"]) is not int
            or payload["meteorology_dataset_id"]
            != simulation.meteorology_dataset_id
        ):
            raise ValueError(
                "Meteorology dataset identity mismatch"
            )

        config = payload["config"]

        if not isinstance(config, dict):
            raise ValueError(
                "Invalid configuration structure"
            )

        missing_fields = required_fields - config.keys()
        unexpected_fields = config.keys() - required_fields

        if missing_fields:
            raise ValueError(
                "Missing configuration fields: "
                + ", ".join(sorted(missing_fields))
            )

        if unexpected_fields:
            raise ValueError(
                "Unexpected configuration fields: "
                + ", ".join(sorted(unexpected_fields))
            )

        for field in integer_fields:
            if type(config[field]) is not int:
                raise ValueError(
                    f"Invalid integer parameter: {field}"
                )

        for field in string_fields:
            if (
                type(config[field]) is not str
                or not config[field].strip()
            ):
                raise ValueError(
                    f"Invalid string parameter: {field}"
                )

        for field in numeric_fields:
            require_numeric(field, config[field])

        if config["precipitation_rate"] is not None:
            require_nonnegative(
                "precipitation_rate",
                config["precipitation_rate"]
            )

        resolved_start_time = normalize_time(
            config["start_time"],
            require_timezone=True
        )

        schema_data = {
            field: config[field]
            for field in schema_fields
        }

        schema_data["start_time"] = resolved_start_time

        SimulationConfig.model_validate(
            schema_data,
            strict=True
        )

        if config["mer_method"] != "degruyter":
            raise ValueError(
                "Unsupported MER method"
            )

        if config["total_particles"] > 1000000:
            raise ValueError(
                "Particle count exceeds supported limit"
            )

        backend_parameters = {
            "vei": 3,
            "particle_density": 2500.0,
            "ventilation_rate": 4000.0,
            "mean_pbl_wind": 7.018,
            "convective_velocity": 2.0,
            "timestep_factor": 1.0,
            "scavenging_a": 8.4e-5,
            "scavenging_b": 0.79
        }

        for field, expected in backend_parameters.items():
            require_equal(
                field,
                config[field],
                expected
            )

        for field in (
            "grid_size",
            "vertical_resolution",
            "timestep"
        ):
            require_positive(
                field,
                config[field]
            )

        for field in (
            "start_elapsed_seconds",
            "release_altitude",
            "altitude_correction"
        ):
            require_nonnegative(
                field,
                config[field]
            )

        require_numeric(
            "dem_elevation",
            config["dem_elevation"]
        )

        if config["timestep_source"] != "M6_LAGRANGIAN":
            raise ValueError(
                "Invalid timestep source"
            )

        turbulence = config["turbulence"]

        if not isinstance(turbulence, dict):
            raise ValueError(
                "Invalid turbulence structure"
            )

        turbulence_service = TurbulenceService(
            ventilation_rate=config["ventilation_rate"],
            pbl_wind_speed=config["mean_pbl_wind"],
            convective_velocity=config["convective_velocity"],
            timestep_factor=config["timestep_factor"]
        )

        expected_turbulence = (
            turbulence_service.parameters()
        )

        if set(turbulence) != set(expected_turbulence):
            raise ValueError(
                "Invalid turbulence parameter fields"
            )

        for field, expected in expected_turbulence.items():
            require_positive(
                f"turbulence.{field}",
                turbulence[field]
            )

            require_equal(
                f"turbulence.{field}",
                turbulence[field],
                expected
            )

        require_equal(
            "timestep",
            config["timestep"],
            expected_turbulence["timestep"]
        )

        mode = config["precipitation_source"]
        rain_rate = config["precipitation_rate"]

        if mode == "manual":
            require_nonnegative(
                "precipitation_rate",
                rain_rate
            )

        elif rain_rate is not None:
            raise ValueError(
                "Nonmanual precipitation rate must be null"
            )

        if mode in {"manual", "imerg", "none"}:
            require_equal(
                "precipitation",
                config["precipitation"],
                0.0
            )

        vent = config["altitude"]
        dem = config["dem_elevation"]
        release = config["release_altitude"]

        expected_release = max(
            vent,
            dem + 1.0
        )

        require_equal(
            "release_altitude",
            release,
            expected_release
        )

        require_equal(
            "altitude_correction",
            config["altitude_correction"],
            expected_release - vent
        )

        column_top = (
            vent + config["eruption_height"]
        )

        if release >= column_top:
            raise ValueError(
                "Release altitude exceeds eruption column"
            )

        for field in database_fields:
            database_value = getattr(simulation, field)
            config_value = config[field]

            if field == "start_time":
                if (
                    normalize_time(database_value)
                    != resolved_start_time
                ):
                    raise ValueError(
                        "Database start time mismatch"
                    )

            elif field in integer_fields:
                if (
                    type(database_value) is not int
                    or database_value != config_value
                ):
                    raise ValueError(
                        f"Database mismatch: {field}"
                    )

            elif field in string_fields:
                if database_value != config_value:
                    raise ValueError(
                        f"Database mismatch: {field}"
                    )

            else:
                require_equal(
                    f"database.{field}",
                    config_value,
                    database_value
                )

        json.dumps(
            config,
            allow_nan=False
        )

        return {
            "source": "json",
            "complete": True,
            "schema_version": payload["schema_version"],
            "simulation_id": simulation.id,
            "meteorology_dataset_id": simulation.meteorology_dataset_id,
            "config": config,
            "missing_fields": [],
            "message": None
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Konfigurasi simulasi tidak ditemukan."
        ) from exc

    except (
        ValueError,
        TypeError,
        OverflowError
    ) as exc:
        raise HTTPException(
            status_code=409,
            detail="Konfigurasi simulasi tidak valid."
        ) from exc

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Konfigurasi simulasi tidak dapat dibaca."
        ) from exc
@router.get(
    "/simulations/{simulation_id}/result",
    response_class=HTMLResponse
)
async def simulation_history_result(
    simulation_id: int,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return RedirectResponse("/login", 303)

    simulation = db.get(
        Simulation,
        simulation_id
    )

    if not simulation or simulation.user_id != user.id:
        return RedirectResponse(
            "/dashboard?error=not_found",
            303
        )

    configuration = load_history_configuration(
        simulation
    )

    return templates.TemplateResponse(
        request=request,
        name="simulations/history_result.html",
        context={
            "request": request,
            "user": user,
            "simulation": simulation,
            "result": simulation.result,
            "configuration": configuration
        }
    )


@router.post("/simulations/{simulation_id}/delete")
async def delete_simulation(
    simulation_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(current_user)
):
    if not user:
        return JSONResponse(
            status_code=401,
            content={
                "success": False,
                "message": "Session login berakhir. Silakan login kembali."
            }
        )

    simulation = db.query(Simulation).filter(
        Simulation.id == simulation_id,
        Simulation.user_id == user.id
    ).first()

    if not simulation:
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "message": "Simulation tidak ditemukan."
            }
        )

    try:
        db.delete(simulation)
        db.commit()
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": "Simulation berhasil dihapus."
            }
        )
    except Exception as exc:
        db.rollback()
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": str(exc)
            }
        )


@router.get("/simulations/create")
async def create_simulation(
    request: Request,
    user: User = Depends(current_user)
):
    if not user:
        return RedirectResponse("/login", 303)

    params = request.query_params

    query = {
        key: params.get(key)
        for key in (
            "volcano", "latitude", "longitude", "altitude"
        )
        if params.get(key) not in (None, "")
    }

    from urllib.parse import urlencode

    url = "/meteorology/config"
    if query:
        url += "?" + urlencode(query)

    return RedirectResponse(url, 303)



@router.get("/simulations/meteorology/{dataset_id}")
async def simulation_meteorology(
    dataset_id: int,
    request: Request,
    latitude: float = -7.5407,
    longitude: float = 110.4462,
    time_index: int = 0,
    start_time: str | None = None,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return JSONResponse(
            {"detail": "Unauthorized"},
            status_code=401
        )

    dataset = get_dataset_or_none(
        db, dataset_id, user
    )

    if not dataset:
        return JSONResponse(
            {"detail": "Meteorology dataset tidak valid."},
            status_code=404
        )

    meteorology = None
    surface = None

    try:
        meteorology = MeteorologyService(
            str(BASE_DIR / dataset.upper_air_path)
        )

        info = meteorology.time_information()
        times = info.get("times", [])

        if not times:
            raise ValueError(
                "Dataset Upper-Air tidak memiliki waktu valid."
            )

        timing = meteorology.resolve_start_time(
            start_time or None,
            time_index
        )

        time_index = timing["lower_index"]
        start_elapsed = timing["elapsed_seconds"]

        grid = dataset_grid_settings(
            meteorology, latitude, longitude
        )

        upper_air = meteorology.atmospheric_profile(
            latitude,
            longitude,
            time_index,
            elapsed_seconds=start_elapsed
        )

        profile = []

        for level in upper_air["profile"]:
            u = float(level["u"])
            v = float(level["v"])

            profile.append({
                **level,
                "wind_speed": math.hypot(u, v)
            })

        upper_air["profile"] = profile

        upper_air["latitude"] = float(latitude)
        upper_air["longitude"] = float(longitude)
        upper_air["time_index"] = int(time_index)
        upper_air["time"] = timing["start_time"]
        upper_air["level_count"] = len(profile)

        surface_profile = None
        surface_info = None

        if dataset.surface_instant_path and dataset.surface_accum_path:
            surface = SurfaceMeteorologyService(
                str(BASE_DIR / dataset.surface_instant_path),
                str(BASE_DIR / dataset.surface_accum_path)
            )

            surface_data = surface.load()

            if time_index >= len(surface_data["times"]):
                raise ValueError(
                    "Time index Surface tidak tersedia pada dataset."
                )

            surface_profile = surface.surface_profile(
                latitude,
                longitude,
                elapsed_seconds=start_elapsed
            )

            surface_info = {
                "time_count": len(surface_data["times"]),
                "precipitation_units": surface_data["precipitation_units"],
                "has_precipitation": True,
                "has_surface_pressure": True,
                "has_friction_velocity": True,
                "has_temperature": True,
                "has_heat_flux": True
            }

        turbulence_parameters = TurbulenceService(
            ventilation_rate=BACKEND_VENTILATION_RATE,
            pbl_wind_speed=BACKEND_MEAN_PBL_WIND,
            convective_velocity=BACKEND_CONVECTIVE_VELOCITY,
            timestep_factor=BACKEND_TIMESTEP_FACTOR
        ).parameters()

        pbl = {
            "ventilation_rate": turbulence_parameters["ventilation_rate"],
            "mean_pbl_wind": turbulence_parameters["pbl_wind_speed"],
            "convective_velocity": turbulence_parameters["convective_velocity"],
            "mixing_height": turbulence_parameters["mixing_height"],
            "sigma_u": turbulence_parameters["sigma_u"],
            "tau_l": turbulence_parameters["tau_l"],
            "timestep": turbulence_parameters["timestep"],
            "timestep_factor": turbulence_parameters["timestep_factor"],
            "diffusivity": turbulence_parameters["diffusivity"]
        }

        return JSONResponse({
            "dataset_id": dataset.id,
            "name": dataset.name,
            "times": [str(x) for x in times],
            "time_count": info.get(
                "time_count",
                info.get("count", len(times))
            ),
            "start_time": timing["start_time"],
            "start_elapsed_seconds": start_elapsed,
            "lower_time_index": timing["lower_index"],
            "upper_time_index": timing["upper_index"],
            "time_fraction": timing["fraction"],
            "interval_seconds": info.get("interval_seconds"),
            "interval_hours": info.get("interval_hours"),
            "elapsed_seconds": info.get("elapsed_seconds", []),
            "grid_resolution": grid["grid_resolution"],
            "domain_radius": grid["domain_radius"],
            "latitude_resolution": grid["latitude_resolution"],
            "longitude_resolution": grid["longitude_resolution"],
            "upper_air": upper_air,
            "surface_info": surface_info,
            "surface": surface_profile,
            "pbl": pbl
        })

    except Exception as exc:
        return JSONResponse(
            {"detail": str(exc)},
            status_code=400
        )

    finally:
        if meteorology:
            meteorology.close()

        if surface:
            surface.close()


@router.get("/api/terrain/info")
async def terrain_info(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    user: User = Depends(current_user)
):
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )

    result = {
        "latitude": latitude,
        "longitude": longitude,
        "terrain": None,
        "landcover": None,
        "errors": {}
    }

    try:
        result["terrain"] = terrain_service.elevation_at(
            latitude, longitude
        )
    except Exception as exc:
        result["errors"]["terrain"] = str(exc)

    try:
        result["landcover"] = landcover_service.surface_at(
            latitude, longitude
        )
    except Exception as exc:
        result["errors"]["landcover"] = str(exc)

    result["status"] = (
        "available"
        if result["terrain"] and result["landcover"]
        else "partial"
        if result["terrain"] or result["landcover"]
        else "unavailable"
    )

    return JSONResponse(result)


@router.get("/api/terrain/status")
async def terrain_status(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    user: User = Depends(current_user)
):
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )

    try:
        return JSONResponse({
            "terrain": terrain_service.get_tile_status(
                latitude, longitude
            ),
            "landcover_tile": landcover_service._tile_name(
                latitude, longitude
            )
        })
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )



@router.post("/simulations/run", response_class=HTMLResponse)
async def run_simulation(
    request: Request,
    meteorology_dataset_id: int = Form(..., gt=0),
    name: str = Form("Volcanic Ash Simulation"),
    volcano: str = Form("Merapi"),
    latitude: float = Form(..., ge=-10.0, le=10.0, allow_inf_nan=False),
    longitude: float = Form(..., ge=95.0, le=145.0, allow_inf_nan=False),
    altitude: float = Form(..., ge=0.0, allow_inf_nan=False),
    eruption_height: float = Form(..., gt=0.0, le=30000.0, allow_inf_nan=False),
    eruption_duration: float = Form(..., gt=0.0, le=72.0, allow_inf_nan=False),
    duration: float = Form(..., gt=0.0, allow_inf_nan=False),
    time_index: int = Form(0, ge=0),
    start_time: str | None = Form(None),
    total_particles: int = Form(50000, ge=1, le=1000000),
    precipitation_source: str = Form("dataset"),
    precipitation_rate: float | None = Form(None),
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    ventilation_rate = BACKEND_VENTILATION_RATE
    mean_pbl_wind = BACKEND_MEAN_PBL_WIND
    convective_velocity = BACKEND_CONVECTIVE_VELOCITY
    timestep_factor = BACKEND_TIMESTEP_FACTOR

    scavenging_a = BACKEND_SCAVENGING_A
    scavenging_b = BACKEND_SCAVENGING_B
    if not user:
        return RedirectResponse("/login", 303)

    dataset = get_dataset_or_none(
        db, meteorology_dataset_id, user
    )

    if not dataset:
        raise HTTPException(
            status_code=400,
            detail="Dataset meteorologi tidak valid."
        )

    service = None
    meteorology = None
    surface = None
    simulation = None

    try:
        meteorology = MeteorologyService(
            str(BASE_DIR / dataset.upper_air_path)
        )

        info = meteorology.time_information()
        timing = meteorology.resolve_start_time(
            start_time or None,
            time_index
        )

        time_index = timing["lower_index"]
        start_elapsed = timing["elapsed_seconds"]
        start_time = timing["start_time"]

        if start_elapsed + duration * 3600.0 > info["elapsed_seconds"][-1]:
            raise ValueError(
                "Durasi simulasi melewati cakupan meteorologi."
            )

        grid = dataset_grid_settings(
            meteorology, latitude, longitude
        )

        if not dataset.surface_instant_path or not dataset.surface_accum_path:
            raise ValueError(
                "Dataset GFS harus memiliki Surface Instant "
                "dan Surface Accumulated."
            )

        surface = SurfaceMeteorologyService(
            str(BASE_DIR / dataset.surface_instant_path),
            str(BASE_DIR / dataset.surface_accum_path)
        )

        surface_profile = surface.surface_profile(
            latitude,
            longitude,
            elapsed_seconds=start_elapsed
        )

        if precipitation_source not in (
            "dataset", "manual", "imerg", "none"
        ):
            raise HTTPException(
                status_code=400,
                detail="Sumber presipitasi tidak dikenal."
            )

        if precipitation_source == "dataset":
            if not surface_profile.get("precipitation_available"):
                raise HTTPException(
                    status_code=400,
                    detail="Presipitasi dataset tidak tersedia."
                )

            try:
                precipitation = float(
                    surface_profile["precipitation"]
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Nilai presipitasi dataset tidak valid."
                ) from exc

            if not math.isfinite(precipitation) or precipitation < 0:
                raise HTTPException(
                    status_code=400,
                    detail="Nilai presipitasi dataset tidak valid."
                )

            precipitation_rate = None

        elif precipitation_source == "manual":
            if (
                precipitation_rate is None
                or not math.isfinite(precipitation_rate)
                or precipitation_rate < 0
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Laju hujan manual harus >= 0 mm/jam."
                )

            precipitation = 0.0

        elif precipitation_source == "imerg":
            precipitation = 0.0
            precipitation_rate = None

        else:
            precipitation = 0.0
            precipitation_rate = None

        meteorology.close()
        meteorology = None

        surface.close()
        surface = None

        config = SimulationConfig(
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            eruption_height=eruption_height,
            eruption_duration=eruption_duration * 3600.0,
            duration=duration * 3600.0,
            time_index=time_index,
            start_time=datetime.fromisoformat(start_time),
            vei=BACKEND_VEI,
            total_particles=total_particles,
            particle_density=BACKEND_PARTICLE_DENSITY,
            grid_resolution=grid["grid_resolution"],
            domain_radius=grid["domain_radius"],
            precipitation=precipitation,
            mer_method=BACKEND_MER_METHOD,
            precipitation_source=precipitation_source,
            precipitation_rate=precipitation_rate,
            scavenging_a=scavenging_a,
            scavenging_b=scavenging_b,
            ventilation_rate=ventilation_rate,
            mean_pbl_wind=mean_pbl_wind,
            convective_velocity=convective_velocity,
            timestep_factor=timestep_factor
        )

        turbulence_params = TurbulenceService(
            ventilation_rate=config.ventilation_rate,
            pbl_wind_speed=config.mean_pbl_wind,
            convective_velocity=config.convective_velocity,
            timestep_factor=config.timestep_factor
        ).parameters()

        effective_dt = float(
            turbulence_params["timestep"]
        )

        print("\n========== INPUT SIMULATION ==========")
        print("Volcano          :", volcano)
        print("Latitude         :", config.latitude)
        print("Longitude        :", config.longitude)
        print("Vent altitude    :", config.altitude)
        print("Eruption height  :", config.eruption_height)
        print("Eruption duration:", config.eruption_duration)
        print("Simulation time  :", config.duration)
        print("Timestep M6      :", effective_dt)
        print("Particles        :", config.total_particles)
        print("Time index       :", config.time_index)
        print("Start time UTC   :", start_time)
        print("Start elapsed    :", start_elapsed)
        print("Rain source      :", config.precipitation_source.upper())

        if config.precipitation_source == "dataset":
            print("Rain dataset     :", dataset.name)
            print(
                "Rain rate at vent:",
                surface_profile.get("precipitation_rate_mm_hour"),
                "mm/jam"
            )

        elif config.precipitation_source == "imerg":
            print("Rain dataset     : NASA GPM IMERG Late Run V07")
            print("Rain resolution  : 0.1 degree")
            print("Rain interval    : 1800 seconds")

        else:
            print(
                "Rain rate        :",
                config.precipitation_rate,
                "mm/jam"
            )
        print("Scavenging A     :", config.scavenging_a)
        print("Scavenging B     :", config.scavenging_b)
        print("Ventilation rate :", config.ventilation_rate)
        print("Mean PBL wind    :", config.mean_pbl_wind)
        print("Convective vel.  :", config.convective_velocity)
        print("Timestep factor  :", config.timestep_factor)
        print("======================================\n")

        simulation = Simulation(
            user_id=user.id,
            meteorology_dataset_id=dataset.id,
            name=name,
            latitude=config.latitude,
            longitude=config.longitude,
            altitude=config.altitude,
            eruption_height=config.eruption_height,
            eruption_duration=config.eruption_duration,
            duration=config.duration,
            timestep=effective_dt,
            time_index=config.time_index,
            start_time=start_time,
            precipitation=config.precipitation,
            total_particles=config.total_particles,
            particle_density=config.particle_density,
            grid_resolution=config.grid_resolution,
            domain_radius=config.domain_radius,
            mer_method=config.mer_method,
            vei=config.vei,
            status="running"
        )

        db.add(simulation)
        db.commit()
        db.refresh(simulation)

        service = get_simulation_service(
            dataset=dataset,
            config=config
        )

        info = service.meteorology.time_information()

        if config.precipitation_source == "imerg":
            bbox = (
                grid["longitude_min"],
                grid["latitude_min"],
                grid["longitude_max"],
                grid["latitude_max"]
            )

            imerg_source = IMERGSource(
                cache_dir=IMERG_CACHE_DIR
            )

            try:
                records = imerg_source.fetch(
                    start_time=start_time,
                    duration=config.duration,
                    bbox=bbox
                )
            finally:
                imerg_source.close()

            imerg_precipitation = IMERGPrecipitationService(
                records=records,
                start_time=start_time,
                start_elapsed_seconds=start_elapsed,
                duration=config.duration
            )

            imerg_precipitation.diagnostic()

            service.dispersion.imerg_precipitation = (
                imerg_precipitation
            )

            print(
                "IMERG rain at vent:",
                imerg_precipitation.rain_at_elapsed(
                    latitude=config.latitude,
                    longitude=config.longitude,
                    elapsed_seconds=start_elapsed
                ),
                "mm/jam",
                flush=True
            )

        result = service.run(config)

        actual_dt = float(
            result["config"]["timestep"]
        )

        simulation.timestep = actual_dt

        mass = result.get("mass_balance") or {}
        deposition = result.get("surface_deposition") or {}

        source_mass = float(
            mass.get("source_mass_kg", 0.0)
        )

        deposited_mass = float(
            mass.get("deposited_mass_kg", 0.0)
        )

        airborne_mass = float(
            mass.get("airborne_mass_kg", 0.0)
        )

        grid_deposited_mass = float(
            deposition.get("total_deposited_mass", 0.0)
        )

        validation = MassBalanceService().validate(
            source_mass=source_mass,
            deposited_mass=deposited_mass,
            airborne_mass=airborne_mass,
            grid_deposited_mass=grid_deposited_mass
        )

        print("\n========== MASS BALANCE TEST ==========")
        print(f"Source mass         : {source_mass:.6f} kg")
        print(f"Deposited mass      : {deposited_mass:.6f} kg")
        print(f"Airborne mass       : {airborne_mass:.6f} kg")
        print(f"Simulated mass      : {validation['simulated_mass']:.6f} kg")
        print(f"Mass error          : {validation['error']:.12f} kg")
        print(f"Relative error      : {validation['relative_error']:.12e}")
        print(f"Grid deposited mass : {grid_deposited_mass:.6f} kg")
        print(f"Grid mass error     : {validation['grid_mass_error']:.12f} kg")
        print(f"Mass balance valid  : {validation['valid']}")
        print(f"Grid balance valid  : {validation['grid_valid']}")
        print(f"Overall valid       : {validation['valid_all']}")
        print("=======================================\n")

        mass["validation"] = validation
        mass["valid"] = validation["valid"]
        mass["grid_valid"] = validation["grid_valid"]
        mass["valid_all"] = validation["valid_all"]
        mass["error"] = validation["error"]
        mass["grid_mass_error"] = validation["grid_mass_error"]

        result["simulation_id"] = simulation.id
        result["volcano_name"] = volcano or "Unknown Volcano"
        result["vei"] = config.vei
        result["simulation_time"] = start_time

        result["input"] = {
            "volcano": volcano or "Unknown Volcano",
            "latitude": config.latitude,
            "longitude": config.longitude,
            "altitude": config.altitude,
            "eruption_height": config.eruption_height,
            "eruption_duration": config.eruption_duration,
            "eruption_duration_hours": config.eruption_duration / 3600.0,
            "vei": config.vei,
            "duration": config.duration,
            "duration_hours": config.duration / 3600.0,
            "timestep": actual_dt,
            "timestep_source": "M6_LAGRANGIAN",
            "precipitation": config.precipitation,
            "precipitation_source": config.precipitation_source,
            "precipitation_source_label": {
                "dataset": f"{dataset.name} — Surface Accumulated",
                "manual": "Manual (mm/jam)",
                "imerg": "NASA GPM IMERG Late Run V07",
                "none": "Tanpa Presipitasi"
            }[config.precipitation_source],
            "precipitation_rate": config.precipitation_rate,
            "total_particles": config.total_particles,
            "particle_density": config.particle_density,
            "grid_resolution": config.grid_resolution,
            "domain_radius": config.domain_radius,
            "grid_resolution_source": (
                f"{dataset.name} — meteorological grid"
            ),
            "domain_radius_source": (
                f"{dataset.name} — dataset spatial extent"
            ),
            "mer_method": config.mer_method,
            "time_index": config.time_index,
            "start_time": start_time,
            "start_elapsed_seconds": start_elapsed,
            "meteorology_time": start_time,
            "meteorology_dataset_id": dataset.id,
            "meteorology_dataset": dataset.name
        }

        result = build_result_display(
            result, config, dataset, info
        )

        output_dir = (
            BASE_DIR / "data" / "simulations" / str(simulation.id)
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        persisted_config = result.get("config")

        if not isinstance(persisted_config, dict):
            raise ValueError(
                "Konfigurasi hasil simulasi tidak tersedia."
            )

        required_config_fields = set(
            SimulationConfig.model_fields
        ) | {
            "start_elapsed_seconds",
            "grid_size",
            "vertical_resolution",
            "timestep",
            "timestep_source",
            "turbulence",
            "release_altitude",
            "dem_elevation",
            "altitude_correction"
        }

        missing_config_fields = (
            required_config_fields - persisted_config.keys()
        )

        if missing_config_fields:
            raise ValueError(
                "Konfigurasi hasil simulasi tidak lengkap: "
                + ", ".join(sorted(missing_config_fields))
            )

        config_payload = {
            "schema_version": 1,
            "simulation_id": simulation.id,
            "meteorology_dataset_id": dataset.id,
            "config": persisted_config
        }

        config_path = output_dir / "config.json"
        config_temp_path = output_dir / "config.json.tmp"

        try:
            config_temp_path.write_text(
                json.dumps(
                    config_payload,
                    default=str,
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=2
                ),
                encoding="utf-8"
            )

            config_temp_path.replace(config_path)

        finally:
            config_temp_path.unlink(missing_ok=True)

        geojson = result.get("geojson") or {}

        files = {
            "trajectory_path": (
                "trajectory.geojson",
                geojson.get("trajectory")
            ),
            "particles_path": (
                "particles.geojson",
                geojson.get("points")
            ),
            "deposition_path": (
                "deposition.geojson",
                geojson.get("deposition")
            ),
            "deposition_grid_path": (
                "deposition_grid.geojson",
                geojson.get("deposition_grid")
            )
        }

        saved_paths = {}

        for key, (filename, data) in files.items():
            if data is None:
                continue

            path = output_dir / filename

            path.write_text(
                json.dumps(data, default=str),
                encoding="utf-8"
            )

            saved_paths[key] = str(
                path.relative_to(BASE_DIR)
            )

        eruption = result.get("eruption") or {}
        mass = result.get("mass_balance") or {}
        deposition = result.get("surface_deposition") or {}

        simulation_result = SimulationResult(
            simulation_id=simulation.id,
            total_mass=eruption.get("total_mass"),
            mer=eruption.get("mer"),
            deposited_mass=mass.get("deposited_mass_kg"),
            airborne_mass=mass.get("airborne_mass_kg"),
            grid_deposited_mass=deposition.get(
                "total_deposited_mass"
            ),
            mass_error=mass.get("error"),
            validation_status=mass.get("valid_all"),
            trajectory_path=saved_paths.get("trajectory_path"),
            particles_path=saved_paths.get("particles_path"),
            deposition_path=saved_paths.get("deposition_path"),
            deposition_grid_path=saved_paths.get("deposition_grid_path")
        )

        db.add(simulation_result)

        simulation.status = "completed"
        simulation.completed_at = datetime.utcnow()

        db.commit()

    except Exception as exc:
        db.rollback()

        if simulation is not None and simulation.id is not None:
            simulation.status = "failed"
            simulation.error_message = str(exc)
            db.commit()

        if (
            isinstance(exc, ValueError)
            and str(exc).startswith("Puncak kolom erupsi ")
            and "melebihi batas profil GFS" in str(exc)
        ):
            query = urlencode({
                "meteorology_dataset_id": meteorology_dataset_id,
                "name": name,
                "volcano": volcano,
                "latitude": latitude,
                "longitude": longitude,
                "altitude": altitude,
                "eruption_height": eruption_height,
                "eruption_duration": eruption_duration,
                "duration": duration,
                "time_index": time_index,
                "start_time": start_time or "",
                "total_particles": total_particles,
                "precipitation_source": precipitation_source,
                "precipitation_rate": (
                    precipitation_rate
                    if precipitation_rate is not None
                    else ""
                ),
                "validation_error": str(exc)
            })

            return RedirectResponse(
                url="/source-config?" + query,
                status_code=303
            )

        raise

    finally:
        if service:
            if getattr(service, "meteorology", None):
                service.meteorology.close()

            if getattr(service, "surface_meteorology", None):
                service.surface_meteorology.close()

        if meteorology:
            meteorology.close()

        if surface:
            surface.close()

    return templates.TemplateResponse(
        request=request,
        name="simulations/result.html",
        context={
            "request": request,
            "user": user,
            "result": result,
            "simulation": simulation
        }
    )

@router.get("/meteorology/config", response_class=HTMLResponse)
async def meteorology_config(
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return RedirectResponse("/login", 303)

    datasets = db.query(MeteorologyDataset).filter(
        MeteorologyDataset.status == "valid"
    ).order_by(
        MeteorologyDataset.created_at.desc()
    ).limit(20).all()

    return templates.TemplateResponse(
        request=request,
        name="meteorology/config.html",
        context={
            "request": request,
            "user": user,
            "datasets": datasets,
            "sources": SOURCE_CONFIG,
            "error": None,
            "message": None,
            "volcano": request.query_params.get("volcano", ""),
            "latitude": request.query_params.get("latitude", ""),
            "longitude": request.query_params.get("longitude", ""),
            "altitude": request.query_params.get("altitude", "")
        }
    )


@router.post("/meteorology/acquire", response_class=HTMLResponse)
async def meteorology_acquire(
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return RedirectResponse("/login", 303)

    try:
        form = await request.form()

        source = form.get("source")
        valid_date = form.get("valid_date")
        forecast_hour = int(
            form.get("forecast_hour") or 0
        )
        latitude = float(
            form.get("latitude")
        )
        longitude = float(
            form.get("longitude")
        )
        duration_hours = int(
            form.get("duration_hours") or 12
        )

        if duration_hours <= 0 or duration_hours > 72:
            raise ValueError(
                "Durasi meteorologi harus 1–72 jam."
            )

        acquired = acquire_noaa_dataset(
            source,
            valid_date,
            forecast_hour,
            latitude,
            longitude,
            user.id,
            duration_hours=duration_hours
        )

        from app.services.netcdf_upload import inspect_netcdf

        upper = BASE_DIR / acquired["paths"]["upper"]
        instant = BASE_DIR / acquired["paths"]["instant"]
        accum = BASE_DIR / acquired["paths"]["accum"]

        upper_meta = inspect_netcdf(
            upper, "upper_air"
        )
        instant_meta = inspect_netcdf(
            instant, "surface"
        )
        accum_meta = inspect_netcdf(
            accum, "surface"
        )

        dataset = MeteorologyDataset(
            name=acquired["name"],
            description=(
                f"Sumber NOAA {acquired['source']}; "
                f"cycle {acquired['cycle']}; "
                f"forecast f{forecast_hour:03d}–"
                f"f{acquired['forecast_end_hour']:03d}; "
                f"durasi {duration_hours} jam."
            ),
            upper_air_path=acquired["paths"]["upper"],
            surface_instant_path=acquired["paths"]["instant"],
            surface_accum_path=acquired["paths"]["accum"],
            start_time=upper_meta.get("start_time"),
            end_time=upper_meta.get("end_time"),
            time_count=upper_meta.get("time_count"),
            interval_hours=upper_meta.get("interval_hours"),
            variables=json.dumps(sorted(set(
                upper_meta.get("variables", []) +
                instant_meta.get("variables", []) +
                accum_meta.get("variables", [])
            ))),
            status="valid",
            uploaded_by=user.id
        )

        db.add(dataset)
        db.commit()

        return RedirectResponse(
            f"/meteorology/config?downloaded=1"
            f"&volcano={form.get('volcano', '')}"
            f"&latitude={latitude}"
            f"&longitude={longitude}"
            f"&altitude={form.get('altitude', '')}",
            303
        )

    except Exception as exc:
        db.rollback()

        datasets = db.query(MeteorologyDataset).filter(
            MeteorologyDataset.status == "valid"
        ).order_by(
            MeteorologyDataset.created_at.desc()
        ).limit(20).all()

        return templates.TemplateResponse(
            request=request,
            name="meteorology/config.html",
            context={
                "request": request,
                "user": user,
                "datasets": datasets,
                "sources": SOURCE_CONFIG,
                "error": str(exc),
                "message": None,
                "volcano": (
                    form.get("volcano", "")
                    if "form" in locals() else ""
                ),
                "latitude": (
                    form.get("latitude", "")
                    if "form" in locals() else ""
                ),
                "longitude": (
                    form.get("longitude", "")
                    if "form" in locals() else ""
                ),
                "altitude": (
                    form.get("altitude", "")
                    if "form" in locals() else ""
                )
            },
            status_code=400
        )


@router.get("/source-config", response_class=HTMLResponse)
async def source_config(
    request: Request,
    user: User = Depends(current_user)
):
    if not user:
        return RedirectResponse("/login", 303)

    return templates.TemplateResponse(
        request=request,
        name="simulations/source_config.html",
        context={
            "request": request,
            "user": user
        }
    )


@router.get("/dispersion", response_class=HTMLResponse)
async def dispersion(
    request: Request,
    user: User = Depends(current_user)
):
    if not user:
        return RedirectResponse("/login", 303)

    params = request.query_params

    q = {
        key: params.get(key)
        for key in (
            "meteorology_dataset_id",
            "volcano",
            "latitude",
            "longitude",
            "altitude",
            "name",
            "eruption_height",
            "eruption_duration",
            "time_index",
            "start_time",
            "total_particles"
        )
        if params.get(key) not in (None, "")
    }

    return templates.TemplateResponse(
        request=request,
        name="simulations/dispersion.html",
        context={
            "request": request,
            "user": user,
            "q": q
        }
    )


@router.get("/reports", response_class=HTMLResponse)
async def reports(
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return RedirectResponse("/login", 303)

    simulations = db.query(Simulation).filter(
        Simulation.user_id == user.id
    ).order_by(
        Simulation.created_at.desc()
    ).all()

    return templates.TemplateResponse(
        request=request,
        name="reports/index.html",
        context={
            "request": request,
            "user": user,
            "simulations": simulations
        }
    )


@router.get("/reports/{simulation_id}/csv")
async def report_csv(
    simulation_id: int,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not user:
        return RedirectResponse("/login", 303)

    simulation = db.get(
        Simulation, simulation_id
    )

    if not simulation or simulation.user_id != user.id:
        return JSONResponse(
            {"detail": "Laporan tidak ditemukan."},
            status_code=404
        )

    result = simulation.result
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(["field", "value"])

    for key, value in [
        ("simulation_id", simulation.id),
        ("name", simulation.name),
        ("status", simulation.status),
        ("created_at", simulation.created_at),
        ("latitude", simulation.latitude),
        ("longitude", simulation.longitude),
        ("altitude_m", simulation.altitude),
        ("eruption_height_m", simulation.eruption_height),
        ("eruption_duration_s", simulation.eruption_duration),
        ("duration_s", simulation.duration),
        ("timestep_s", simulation.timestep),
        ("precipitation", simulation.precipitation),
        ("particles", simulation.total_particles),
        ("grid_resolution_m", simulation.grid_resolution),
        ("domain_radius_m", simulation.domain_radius)
    ]:
        writer.writerow([key, value])

    if result:
        for key, value in [
            ("MER_kg_s", result.mer),
            ("total_mass_kg", result.total_mass),
            ("deposited_mass_kg", result.deposited_mass),
            ("airborne_mass_kg", result.airborne_mass),
            ("grid_deposited_mass_kg", result.grid_deposited_mass),
            ("mass_error", result.mass_error),
            ("mass_balance_valid", result.validation_status)
        ]:
            writer.writerow([key, value])

    buffer.seek(0)

    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f"attachment; filename="
                f"simulation-{simulation.id}-report.csv"
            )
        }
    )
