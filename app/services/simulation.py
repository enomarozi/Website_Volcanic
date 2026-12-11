from app.services.execution_timer import execution_timer, timed_call
from typing import Any
from app.schemas.simulation import SimulationConfig
from app.services.deposition_grid import DepositionGridService
import math
import numpy as np
class SimulationService:
    def __init__(
        self,
        meteorology,
        eruption,
        particle,
        dispersion,
        geojson,
        concentration=None,
        landcover=None,
        surface_meteorology=None,
        terrain=None
    ):
        self.meteorology = meteorology
        self.eruption = eruption
        self.particle = particle
        self.dispersion = dispersion
        self.geojson = geojson
        self.concentration = concentration
        self.landcover = landcover
        self.terrain = terrain
        if surface_meteorology is None:
            surface_meteorology = getattr(
                dispersion, "surface_meteorology", None
            )
        self.deposition_grid = DepositionGridService(cell_size=0.01)
        self.surface_meteorology = surface_meteorology
        self.dispersion.terrain = terrain
        self.dispersion.landcover = landcover
        self.dispersion.surface_meteorology = surface_meteorology
    @execution_timer("Computation total")
    def run(self, config: SimulationConfig) -> dict[str, Any]:
        if not isinstance(config, SimulationConfig):
            raise TypeError(
                "Konfigurasi simulasi wajib menggunakan SimulationConfig."
            )



        info = self.meteorology.time_information()
        if not info.get("times"):
            raise ValueError(
                "Dataset meteorologi tidak memiliki waktu yang valid."
            )
        timing = self.meteorology.resolve_start_time(
            config.start_time,
            config.time_index
        )
        time_index = timing["lower_index"]
        start_elapsed = timing["elapsed_seconds"]
        if (
            start_elapsed + float(config.duration)
            > float(info["elapsed_seconds"][-1])
        ):
            raise ValueError(
                "Durasi simulasi melewati cakupan meteorologi."
            )
        if self.terrain is None:
            raise RuntimeError("TerrainService wajib tersedia.")
        latitude = float(config.latitude)
        longitude = float(config.longitude)
        source_altitude = float(config.altitude)
        eruption_height = float(config.eruption_height)
        if not all(math.isfinite(v) for v in (
            latitude, longitude, source_altitude, eruption_height
        )):
            raise ValueError(
                "Parameter lokasi atau tinggi erupsi tidak valid."
            )
        if eruption_height <= 0:
            raise ValueError(
                "Tinggi erupsi harus lebih besar dari 0."
            )
        terrain_data = self.terrain.elevation_at(
            latitude, longitude
        )
        ground_elevation = float(terrain_data["elevation"])
        if not math.isfinite(ground_elevation):
            raise ValueError(
                "Elevasi DEM sumber erupsi tidak valid."
            )
        release_clearance = 1.0
        release_altitude = max(
            source_altitude,
            ground_elevation + release_clearance
        )
        altitude_correction = (
            release_altitude - source_altitude
        )
        column_top = source_altitude + eruption_height
        release_height = column_top - release_altitude
        if release_height <= 0:
            raise ValueError(
                "Elevasi pelepasan partikel mencapai atau "
                "melebihi puncak kolom erupsi."
            )
        profile = self.meteorology.bilinear_profile_at_elapsed(
            latitude,
            longitude,
            start_elapsed
        )
        if not isinstance(profile, dict) or "altitude" not in profile:
            raise ValueError(
                "Profil GFS tidak menyediakan data altitude yang valid."
            )
        z = np.asarray(
            profile["altitude"], dtype=float
        )
        z = z[np.isfinite(z)]
        if z.size < 2:
            raise ValueError(
                "Profil GFS memiliki kurang dari dua level ketinggian valid."
            )
        gfs_min = float(np.min(z))
        gfs_max = float(np.max(z))
        maximum_eruption_height = (
            gfs_max - source_altitude
        )
        if release_altitude < gfs_min:
            raise ValueError(
                f"Ketinggian pelepasan {release_altitude:.2f} m AMSL "
                f"berada di bawah batas profil GFS "
                f"{gfs_min:.2f} m AMSL."
            )
        if release_altitude >= gfs_max:
            raise ValueError(
                f"Ketinggian pelepasan {release_altitude:.2f} m AMSL "
                f"mencapai atau melebihi batas GFS "
                f"{gfs_max:.2f} m AMSL."
            )
        if column_top > gfs_max:
            raise ValueError(
                f"Puncak kolom erupsi {column_top:.2f} m AMSL "
                f"melebihi batas profil GFS {gfs_max:.2f} m AMSL. "
                f"Tinggi erupsi maksimum pada lokasi ini adalah "
                f"{maximum_eruption_height:.2f} m AGL. "
                "Kurangi tinggi erupsi atau gunakan dataset GFS "
                "dengan cakupan vertikal lebih tinggi."
            )
        atmospheric = timed_call("Atmospheric profile", self.meteorology.atmospheric_profile, 
            latitude,
            longitude,
            time_index,
            elapsed_seconds=start_elapsed
        )
        eruption = timed_call("Eruption / MER", self.eruption.calculate, 
            atmospheric,
            eruption_height,
            config.eruption_duration,
            vent_altitude=source_altitude
        )
        summary = timed_call("Particle summary", self.particle.create_particle_summary, 
            eruption["total_mass"]
        )
        particles = timed_call("Particle generation", self.particle.create_particles, 
            eruption["total_mass"],
            latitude,
            longitude,
            release_altitude,
            eruption_height=release_height,
            eruption_duration=config.eruption_duration
        )
        if not particles:
            raise ValueError(
                "Tidak ada partikel yang berhasil dibuat."
            )
        altitudes = np.asarray(
            [float(p["altitude"]) for p in particles],
            dtype=float
        )
        if not np.all(np.isfinite(altitudes)):
            raise ValueError(
                "Terdapat ketinggian injeksi partikel yang tidak valid."
            )
        injection_min = float(np.min(altitudes))
        injection_max = float(np.max(altitudes))
        if injection_min < gfs_min or injection_max > gfs_max:
            raise ValueError(
                f"Ketinggian injeksi partikel "
                f"{injection_min:.2f}–{injection_max:.2f} m AMSL "
                f"berada di luar profil GFS "
                f"{gfs_min:.2f}–{gfs_max:.2f} m AMSL."
            )
        grid = self.meteorology.nearest_grid(
            latitude,
            longitude
        )
        turbulence = getattr(
            self.dispersion, "turbulence", None
        )
        if turbulence is None:
            raise RuntimeError(
                "TurbulenceService wajib tersedia."
            )
        turbulence_params = turbulence.parameters()
        effective_dt = float(
            turbulence_params["timestep"]
        )
        if not math.isfinite(effective_dt) or effective_dt <= 0:
            raise ValueError(
                "Timestep hasil perhitungan M6 tidak valid."
            )
        duration = float(config.duration)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(
                "Durasi simulasi harus lebih besar dari 0."
            )
        disp = self.dispersion.simulate(
            particles,
            duration,
            effective_dt,
            time_index,
            start_elapsed_seconds=start_elapsed
        )
        from app.services.dispersion_validator import validate_dispersion
        timed_call("Dispersion validation", validate_dispersion, disp)
        trajectories = disp["trajectories"]
        deposited = [
            p for p in trajectories
            if p.get("status") == "deposited"
        ]
        active = [
            p for p in trajectories
            if p.get("status") == "active"
        ]
        unclassified = [
            p for p in trajectories
            if p.get("status") not in ("deposited", "active")
        ]
        source_mass = float(eruption["total_mass"])

        if not math.isfinite(source_mass) or source_mass <= 0:
            raise ValueError("Invalid source mass.")

        if len(trajectories) != len(particles):
            raise ValueError("Particle count mismatch.")

        if unclassified:
            raise ValueError("Unclassified particle status.")

        deposited_mass = sum(
            float(p.get("mass", 0.0))
            for p in deposited
        )
        airborne_mass = sum(
            float(p.get("mass", 0.0))
            for p in active
        )
        unclassified_mass = sum(
            float(p.get("mass", 0.0))
            for p in unclassified
        )
        mass_error = (
            source_mass - deposited_mass - airborne_mass
        )
        accounted_mass = (
            deposited_mass + airborne_mass + unclassified_mass
        )
        total_mass_residual = (
            source_mass - accounted_mass
        )

        if not all(
            math.isfinite(value) and value >= 0
            for value in (deposited_mass, airborne_mass)
        ):
            raise ValueError("Invalid classified mass.")

        if deposited_mass + airborne_mass <= 0:
            raise ValueError("Invalid classified mass denominator.")

        from app.services.mass_balance import MassBalanceService

        runtime_mass_balance = MassBalanceService().validate(
            source_mass=source_mass,
            deposited_mass=deposited_mass,
            airborne_mass=airborne_mass
        )

        if not runtime_mass_balance["valid"]:
            raise ValueError("Mass balance validation failed.")

        mechanism_mass = {}
        scavenging_mass = {}
        scavenging_particles = {}
        for p in deposited:
            dep = p.get("deposition") or {}
            mass = float(p.get("mass", 0.0))
            mechanism = dep.get("mechanism") or "unknown"
            mechanism_mass[mechanism] = (
                mechanism_mass.get(mechanism, 0.0) + mass
            )
            kind = dep.get("scavenging_type")
            if mechanism == "wet" and kind in ("in-cloud", "below-cloud"):
                scavenging_mass[kind] = (
                    scavenging_mass.get(kind, 0.0) + mass
                )
                scavenging_particles[kind] = (
                    scavenging_particles.get(kind, 0) + 1
                )
        grid_size = 0.1
        vertical_resolution = 500.0
        concentration = (
            timed_call("Concentration", self.concentration.accumulate, 
                trajectories,
                config.latitude,
                config.longitude,
                dlat=grid_size,
                dlon=grid_size,
                dz=vertical_resolution,
                active_only=True
            )
            if self.concentration else None
        )
        surface = (
            timed_call("Surface deposition", self.concentration.surface_deposition, 
                deposited,
                dlat=grid_size,
                dlon=grid_size,
                origin_latitude=config.latitude,
                origin_longitude=config.longitude
            )
            if self.concentration else None
        )
        deposition_records = []
        for particle in deposited:
            deposition = particle.get("deposition") or {}
            if not deposition:
                continue
            deposition_records.append({
                "latitude": float(deposition["latitude"]),
                "longitude": float(deposition["longitude"]),
                "altitude": float(deposition.get("altitude", 0.0)),
                "mass": float(particle.get("mass", 0.0))
            })
        deposition_grid = timed_call("Deposition grid", self.deposition_grid.accumulate, 
            deposition_records
        )
        spatial = (
            timed_call("Spatial analysis", self.concentration.plume_metrics, 
                eruption["mean_wind_speed"],
                duration,
                dlat=grid_size,
                dlon=grid_size,
                latitude=config.latitude
            )
            if self.concentration else None
        )
        (
            trajectory_geojson,
            point_geojson,
            deposition_geojson
        ) = timed_call("Particle GeoJSON", self.geojson.build_particle_collections, disp)
        grid_geojson = timed_call("Grid GeoJSON", self.geojson.grid_to_feature_collection, 
            deposition_grid
        )
        closure = (
            100.0 * (deposited_mass + airborne_mass) / source_mass
            if source_mass > 0 else None
        )
        total_closure = (
            100.0 * accounted_mass / source_mass
            if source_mass > 0 else None
        )
        serialized_config = config.model_dump()
        serialized_config.update({
            "start_time": timing["start_time"],
            "time_index": time_index,
            "start_elapsed_seconds": start_elapsed,
            "grid_size": grid_size,
            "vertical_resolution": vertical_resolution,
            "timestep": effective_dt,
            "timestep_source": "M6_LAGRANGIAN",
            "turbulence": turbulence_params,
            "release_altitude": release_altitude,
            "dem_elevation": ground_elevation,
            "altitude_correction": altitude_correction
        })
        result = {
            "config": serialized_config,
            "meteorology": {
                **info,
                "time_index": time_index,
                "times": [str(t) for t in info["times"]]
            },
            "location": {
                "latitude": config.latitude,
                "longitude": config.longitude,
                "altitude": config.altitude,
                "grid": grid,
                "dem_elevation": ground_elevation,
                "release_altitude": release_altitude,
                "altitude_correction": altitude_correction,
                "release_clearance": release_clearance
            },
            "atmospheric": atmospheric,
            "eruption": eruption,
            "particle_summary": summary,
            "particles": {
                "total": len(particles),
                "groups": particles
            },
            "dispersion": {
                "particle_count": len(trajectories),
                "duration": duration,
                "dt": effective_dt,
                "steps": disp["steps"],
                "trajectories": trajectories
            },
            "concentration": concentration,
            "surface_deposition": surface,
            "deposition_grid": deposition_grid,
            "spatial_analysis": spatial,
            "mass_balance": {
                "source_mass_kg": source_mass,
                "deposited_mass_kg": deposited_mass,
                "airborne_mass_kg": airborne_mass,
                "unclassified_mass_kg": unclassified_mass,
                "residual_kg": mass_error,
                "total_residual_kg": total_mass_residual,
                "closure_percent": closure,
                "total_closure_percent": total_closure,
                "deposition_mechanism_mass_kg": mechanism_mass,
                "scavenging_mass_kg": scavenging_mass,
                "scavenging_particles": scavenging_particles,
                "total": len(trajectories),
                "deposited": len(deposited),
                "active": len(active),
                "unclassified": len(unclassified),
                "total_particles": len(trajectories),
                "deposited_particles": len(deposited),
                "active_particles": len(active),
                "unclassified_particles": len(unclassified)
            },
            "geojson": {
                "trajectory": trajectory_geojson,
                "points": point_geojson,
                "deposition": deposition_geojson,
                "deposition_grid": grid_geojson
            }
        }
        return result
    def close(self):
        if self.landcover:
            self.landcover.close()
        if self.terrain:
            self.terrain.close()
