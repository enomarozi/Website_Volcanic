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
        self.concentration = concentration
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
        atmospheric = self.meteorology.atmospheric_profile(
            latitude,
            longitude,
            time_index,
            elapsed_seconds=start_elapsed
        )
        eruption = self.eruption.calculate(
            atmospheric,
            eruption_height,
            config.eruption_duration,
            vent_altitude=source_altitude
        )
        summary = self.particle.create_particle_summary(
            eruption["total_mass"]
        )
        particles = self.particle.create_particles(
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
        from collections import Counter, defaultdict
        if isinstance(disp, dict):
            pass
        else:
            pass
        particle_data = None
        if isinstance(disp, list):
            particle_data = disp
        elif isinstance(disp, dict):
            for key in ("particles", "particle_results", "results", "trajectories"):
                value = disp.get(key)
                if isinstance(value, list):
                    particle_data = value
                    break
        if particle_data is None:
            pass
        elif not all(isinstance(p, dict) for p in particle_data):
            pass
        else:
            counts = Counter()
            masses = defaultdict(float)
            if particle_data:
                pass
            for particle in particle_data:
                status = particle.get("status", "unknown")
                deposition = particle.get("deposition") or {}
                if not isinstance(deposition, dict):
                    deposition = {}
                if status == "deposited":
                    category = (
                        deposition.get("mechanism")
                        or "deposited_unknown"
                    )
                else:
                    category = status
                counts[category] += 1
                masses[category] += float(particle.get("mass", 0.0))
            total_mass = sum(masses.values())
            for category in sorted(masses):
                mass = masses[category]
                percentage = mass / total_mass * 100 if total_mass else 0.0
        from tests.validate_dispersion import validate_dispersion
        validate_dispersion(disp)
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
        from collections import Counter
        reference = {
            "gravitational": 7885,
            "dry": 30370,
            "wet": 11666,
            "active": 79
        }
        expected_total = len(particles)
        actual_total = len(trajectories)
        counts = Counter()
        for p in trajectories:
            status = p.get("status")
            deposition = p.get("deposition") or {}
            if status == "deposited":
                category = deposition.get("mechanism") or "unknown"
            elif status == "active":
                category = "active"
            else:
                category = "unknown"
            counts[category] += 1
        source_ids = [
            p.get("particle_id", p.get("id"))
            for p in particles
        ]
        result_ids = [
            p.get("particle_id", p.get("id"))
            for p in trajectories
        ]
        gravity_count = counts["gravitational"]
        dry_count = counts["dry"]
        wet_count = counts["wet"]
        active_count = counts["active"]
        classified_total = (
            gravity_count
            + dry_count
            + wet_count
            + active_count
        )
        for category, count in reference.items():
            pass
        for category, count in sorted(counts.items()):
            pass
        tests = [
            (
                "Reference total equals 50000",
                sum(reference.values()) == 50000
            ),
            (
                "Source particles available",
                expected_total > 0
            ),
            (
                "Result count equals source count",
                actual_total == expected_total
            ),
            (
                "Dispersion particle count valid",
                disp.get("particle_count") == actual_total
            ),
            (
                "Source IDs available",
                all(pid is not None for pid in source_ids)
            ),
            (
                "Result IDs available",
                all(pid is not None for pid in result_ids)
            ),
            (
                "Source IDs unique",
                len(set(source_ids)) == expected_total
            ),
            (
                "Result IDs unique",
                len(set(result_ids)) == actual_total
            ),
            (
                "Source and result IDs identical",
                set(source_ids) == set(result_ids)
            ),
            (
                "No unclassified particle status",
                len(unclassified) == 0
            ),
            (
                "All categories recognized",
                set(counts).issubset(reference)
            ),
            (
                "Gravity count nonnegative",
                gravity_count >= 0
            ),
            (
                "Dry count nonnegative",
                dry_count >= 0
            ),
            (
                "Wet count nonnegative",
                wet_count >= 0
            ),
            (
                "Active count nonnegative",
                active_count >= 0
            ),
            (
                "Deposited mechanism count valid",
                gravity_count + dry_count + wet_count
                == len(deposited)
            ),
            (
                "Active count valid",
                active_count == len(active)
            ),
            (
                "Final status partition valid",
                len(deposited) + len(active) == actual_total
            ),
            (
                "Classified count equals result count",
                classified_total == actual_total
            ),
            (
                "Particle count conservation",
                classified_total == expected_total
            )
        ]
        for name, passed in tests:
            pass
        total_tests = len(tests)
        passed_tests = sum(bool(passed) for _, passed in tests)
        failed_tests = [
            name for name, passed in tests
            if not passed
        ]
        if failed_tests:
            for name in failed_tests:
                pass
        else:
            pass
        source_mass = float(eruption["total_mass"])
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
        REL_TOL = 1e-10
        ABS_TOL = 1e-6
        a2_tests = []
        def a2_check(group, name, passed):
            passed = bool(passed)
            a2_tests.append((group, name, passed))
        def a2_close(actual, expected):
            return math.isclose(
                actual,
                expected,
                rel_tol=REL_TOL,
                abs_tol=ABS_TOL
            )
        def a2_id(p):
            return p.get("particle_id", p.get("id"))
        a2_categories = (
            "gravitational",
            "dry",
            "wet",
            "active"
        )
        a2_source_count = len(particles)
        a2_packet_mass = source_mass / a2_source_count
        a2_source_masses = [
            float(p["mass"])
            for p in particles
        ]
        a2_result_masses = [
            float(p["mass"])
            for p in trajectories
        ]
        a2_check(
            "A.2.1",
            "Source mass finite and positive",
            math.isfinite(source_mass) and source_mass > 0
        )
        a2_check(
            "A.2.1",
            "Expected packet mass finite and positive",
            math.isfinite(a2_packet_mass) and a2_packet_mass > 0
        )
        a2_check(
            "A.2.1",
            "All source packet masses finite and positive",
            all(
                math.isfinite(m) and m > 0
                for m in a2_source_masses
            )
        )
        a2_check(
            "A.2.1",
            "All source packets match expected packet mass",
            all(
                a2_close(m, a2_packet_mass)
                for m in a2_source_masses
            )
        )
        a2_check(
            "A.2.1",
            "Source packet mass sum matches eruption mass",
            a2_close(
                math.fsum(a2_source_masses),
                source_mass
            )
        )
        a2_check(
            "A.2.1",
            "All result packet masses finite and positive",
            all(
                math.isfinite(m) and m > 0
                for m in a2_result_masses
            )
        )
        a2_source_map = {
            a2_id(p): float(p["mass"])
            for p in particles
        }
        a2_result_map = {
            a2_id(p): float(p["mass"])
            for p in trajectories
        }
        a2_common_ids = (
            set(a2_source_map)
            & set(a2_result_map)
        )
        a2_mass_errors = [
            abs(
                a2_source_map[pid]
                - a2_result_map[pid]
            )
            for pid in a2_common_ids
        ]
        a2_max_packet_error = max(
            a2_mass_errors,
            default=0.0
        )
        a2_check(
            "A.2.2",
            "Source mass map contains all packets",
            len(a2_source_map) == len(particles)
        )
        a2_check(
            "A.2.2",
            "Result mass map contains all packets",
            len(a2_result_map) == len(trajectories)
        )
        a2_check(
            "A.2.2",
            "Source and result mass IDs identical",
            set(a2_source_map) == set(a2_result_map)
        )
        a2_check(
            "A.2.2",
            "Individual packet mass preserved",
            len(a2_common_ids) == a2_source_count
            and all(
                a2_close(
                    a2_source_map[pid],
                    a2_result_map[pid]
                )
                for pid in a2_common_ids
            )
        )
        a2_grouped = {
            category: []
            for category in a2_categories
        }
        for p in trajectories:
            status = p.get("status")
            if status == "active":
                category = "active"
            elif status == "deposited":
                category = (
                    p.get("deposition") or {}
                ).get("mechanism")
            else:
                category = None
            if category in a2_grouped:
                a2_grouped[category].append(
                    float(p["mass"])
                )
        a2_actual = {
            "gravitational": float(
                mechanism_mass.get("gravitational", 0.0)
            ),
            "dry": float(
                mechanism_mass.get("dry", 0.0)
            ),
            "wet": float(
                mechanism_mass.get("wet", 0.0)
            ),
            "active": float(airborne_mass)
        }
        a2_expected = {}
        for category in a2_categories:
            count = len(a2_grouped[category])
            expected_by_count = (
                count * a2_packet_mass
            )
            expected_by_sum = math.fsum(
                a2_grouped[category]
            )
            actual = a2_actual[category]
            a2_expected[category] = expected_by_sum
            error = abs(
                actual - expected_by_sum
            )
            a2_check(
                "A.2.3",
                f"{category} mass matches N x mi",
                a2_close(
                    actual,
                    expected_by_count
                )
            )
            a2_check(
                "A.2.3",
                f"{category} mass matches independent sum",
                a2_close(
                    actual,
                    expected_by_sum
                )
            )
            a2_check(
                "A.2.3",
                f"{category} mass finite and nonnegative",
                math.isfinite(actual) and actual >= 0
            )
        a2_expected_deposited = math.fsum(
            a2_expected[category]
            for category in (
                "gravitational",
                "dry",
                "wet"
            )
        )
        a2_expected_active = a2_expected["active"]
        a2_actual_mechanism_sum = math.fsum(
            a2_actual[category]
            for category in (
                "gravitational",
                "dry",
                "wet"
            )
        )
        a2_check(
            "A.2.4",
            "Deposited mass matches independent mechanism sum",
            a2_close(
                deposited_mass,
                a2_expected_deposited
            )
        )
        a2_check(
            "A.2.4",
            "Deposited mass matches actual mechanism sum",
            a2_close(
                deposited_mass,
                a2_actual_mechanism_sum
            )
        )
        a2_check(
            "A.2.4",
            "Deposited mass matches deposited count x mi",
            a2_close(
                deposited_mass,
                len(deposited) * a2_packet_mass
            )
        )
        a2_check(
            "A.2.4",
            "Airborne mass matches independent active sum",
            a2_close(
                airborne_mass,
                a2_expected_active
            )
        )
        a2_check(
            "A.2.4",
            "Airborne mass matches active count x mi",
            a2_close(
                airborne_mass,
                len(active) * a2_packet_mass
            )
        )
        a2_check(
            "A.2.4",
            "Unclassified mass equals zero",
            a2_close(unclassified_mass, 0.0)
        )
        for group in (
            "A.2.1",
            "A.2.2",
            "A.2.3",
            "A.2.4"
        ):
            group_tests = [
                t for t in a2_tests
                if t[0] == group
            ]
            group_passed = sum(
                t[2] for t in group_tests
            )
        a2_failed = [
            (group, name)
            for group, name, passed in a2_tests
            if not passed
        ]
        if a2_failed:
            for group, name in a2_failed:
                pass
        else:
            pass
        a2_total = len(a2_tests)
        a2_passed = sum(t[2] for t in a2_tests)
        a3_rel_tol = 1e-10
        a3_abs_tol = 1e-9
        a3_tests = []
        def a3_check(group, name, passed):
            passed = bool(passed)
            a3_tests.append((group, name, passed))
        def a3_close(actual, expected):
            return math.isclose(
                actual,
                expected,
                rel_tol=a3_rel_tol,
                abs_tol=a3_abs_tol
            )
        a3_categories = (
            "gravitational",
            "dry",
            "wet",
            "active"
        )
        a3_masses = {
            "gravitational": float(
                mechanism_mass.get("gravitational", 0.0)
            ),
            "dry": float(
                mechanism_mass.get("dry", 0.0)
            ),
            "wet": float(
                mechanism_mass.get("wet", 0.0)
            ),
            "active": float(airborne_mass)
        }
        a3_counts = {
            category: 0
            for category in a3_categories
        }
        a3_grouped = {
            category: []
            for category in a3_categories
        }
        for p in trajectories:
            status = p.get("status")
            if status == "active":
                category = "active"
            elif status == "deposited":
                category = (
                    p.get("deposition") or {}
                ).get("mechanism")
            else:
                category = None
            if category in a3_counts:
                a3_counts[category] += 1
                a3_grouped[category].append(
                    float(p["mass"])
                )
        a3_total_particles = len(particles)
        a3_result_mass = math.fsum(
            float(p["mass"])
            for p in trajectories
        )
        a3_classified_mass = math.fsum(
            a3_masses.values()
        )
        a3_check(
            "A.3.1",
            "Source mass finite and positive",
            math.isfinite(source_mass) and source_mass > 0
        )
        a3_check(
            "A.3.1",
            "Result mass finite and positive",
            math.isfinite(a3_result_mass)
            and a3_result_mass > 0
        )
        a3_check(
            "A.3.1",
            "Classified mass finite and positive",
            math.isfinite(a3_classified_mass)
            and a3_classified_mass > 0
        )
        a3_check(
            "A.3.1",
            "Source particle count positive",
            a3_total_particles > 0
        )
        if not all(t[2] for t in a3_tests):
            raise ValueError(
                "A.3 invalid mass percentage denominator"
            )
        a3_percentages = {}
        a3_max_error = 0.0
        for category in a3_categories:
            mass = a3_masses[category]
            count = a3_counts[category]
            actual = (
                mass / source_mass * 100.0
            )
            expected_by_count = (
                count / a3_total_particles * 100.0
            )
            expected_by_mass = (
                math.fsum(a3_grouped[category])
                / source_mass * 100.0
            )
            percentage_by_result_mass = (
                mass / a3_result_mass * 100.0
            )
            error = abs(
                actual - expected_by_count
            )
            a3_max_error = max(
                a3_max_error,
                error
            )
            a3_percentages[category] = actual
            a3_check(
                "A.3.2",
                f"{category} percentage matches particle ratio",
                a3_close(
                    actual,
                    expected_by_count
                )
            )
            a3_check(
                "A.3.2",
                f"{category} percentage matches independent mass",
                a3_close(
                    actual,
                    expected_by_mass
                )
            )
            a3_check(
                "A.3.2",
                f"{category} denominator agreement",
                a3_close(
                    actual,
                    percentage_by_result_mass
                )
            )
            a3_check(
                "A.3.2",
                f"{category} percentage within valid range",
                math.isfinite(actual)
                and -a3_abs_tol <= actual <= 100.0 + a3_abs_tol
            )
        a3_deposited = (
            deposited_mass / source_mass * 100.0
        )
        a3_airborne = (
            airborne_mass / source_mass * 100.0
        )
        a3_expected_deposited = (
            len(deposited)
            / a3_total_particles * 100.0
        )
        a3_expected_airborne = (
            len(active)
            / a3_total_particles * 100.0
        )
        a3_deposited_mechanisms = math.fsum(
            a3_percentages[category]
            for category in (
                "gravitational",
                "dry",
                "wet"
            )
        )
        a3_unclassified = (
            unclassified_mass / source_mass * 100.0
        )
        a3_check(
            "A.3.3",
            "Deposited percentage matches particle ratio",
            a3_close(
                a3_deposited,
                a3_expected_deposited
            )
        )
        a3_check(
            "A.3.3",
            "Deposited percentage matches mechanism sum",
            a3_close(
                a3_deposited,
                a3_deposited_mechanisms
            )
        )
        a3_check(
            "A.3.3",
            "Airborne percentage matches particle ratio",
            a3_close(
                a3_airborne,
                a3_expected_airborne
            )
        )
        a3_check(
            "A.3.3",
            "Airborne percentage matches active mechanism",
            a3_close(
                a3_airborne,
                a3_percentages["active"]
            )
        )
        a3_check(
            "A.3.3",
            "Deposited and airborne percentages valid",
            all(
                math.isfinite(value)
                and -a3_abs_tol <= value <= 100.0 + a3_abs_tol
                for value in (
                    a3_deposited,
                    a3_airborne
                )
            )
        )
        a3_check(
            "A.3.3",
            "Unclassified percentage equals zero",
            a3_close(
                a3_unclassified,
                0.0
            )
        )
        a3_total_percentage = math.fsum(
            a3_percentages.values()
        )
        a3_total_status_percentage = math.fsum(
            (a3_deposited, a3_airborne)
        )
        a3_percentage_error = abs(
            100.0 - a3_total_percentage
        )
        a3_reference_counts = {
            "gravitational": 7885,
            "dry": 30370,
            "wet": 11666,
            "active": 79
        }
        a3_reference_percentage = {
            category: count / 50000 * 100.0
            for category, count
            in a3_reference_counts.items()
        }
        a3_reference_total = math.fsum(
            a3_reference_percentage.values()
        )
        a3_check(
            "A.3.4",
            "Document percentage sum equals 100",
            a3_close(
                a3_reference_total,
                100.0
            )
        )
        a3_check(
            "A.3.4",
            "Mechanism percentage sum equals 100",
            a3_close(
                a3_total_percentage,
                100.0
            )
        )
        a3_check(
            "A.3.4",
            "Status percentage sum equals 100",
            a3_close(
                a3_total_status_percentage,
                100.0
            )
        )
        a3_check(
            "A.3.4",
            "Mechanism and status percentages agree",
            a3_close(
                a3_total_percentage,
                a3_total_status_percentage
            )
        )
        for group in (
            "A.3.1",
            "A.3.2",
            "A.3.3",
            "A.3.4"
        ):
            group_tests = [
                t for t in a3_tests
                if t[0] == group
            ]
            group_passed = sum(
                t[2] for t in group_tests
            )
        a3_failed = [
            (group, name)
            for group, name, passed in a3_tests
            if not passed
        ]
        if a3_failed:
            for group, name in a3_failed:
                pass
        else:
            pass
        a3_total = len(a3_tests)
        a3_passed = sum(t[2] for t in a3_tests)
        grid_size = 0.1
        vertical_resolution = 500.0
        from app.services.mass_balance import MassBalanceService
        a4_service = MassBalanceService()
        a4_rel_tol = 1e-10
        a4_abs_tol = 1e-9
        a4_tests = []
        def a4_check(group, name, passed):
            passed = bool(passed)
            a4_tests.append((group, name, passed))
        def a4_close(actual, expected):
            return math.isclose(
                actual,
                expected,
                rel_tol=a4_rel_tol,
                abs_tol=a4_abs_tol
            )
        a4_production_rel = a4_service.relative_tolerance
        a4_production_abs = a4_service.absolute_tolerance
        a4_check(
            "A.4.1",
            "Default relative tolerance matches 1e-6",
            a4_production_rel == 1e-6
        )
        a4_check(
            "A.4.1",
            "Default absolute tolerance matches 1e-12",
            a4_production_abs == 1e-12
        )
        a4_check(
            "A.4.1",
            "Relative tolerance finite and positive",
            math.isfinite(a4_production_rel)
            and a4_production_rel > 0
        )
        a4_check(
            "A.4.1",
            "Absolute tolerance finite and positive",
            math.isfinite(a4_production_abs)
            and a4_production_abs > 0
        )
        a4_result = a4_service.validate(
            source_mass=source_mass,
            deposited_mass=deposited_mass,
            airborne_mass=airborne_mass
        )
        a4_expected_simulated = math.fsum(
            (deposited_mass, airborne_mass)
        )
        a4_expected_error = (
            source_mass - a4_expected_simulated
        )
        a4_expected_relative = (
            abs(a4_expected_error)
            / max(source_mass, a4_production_abs)
        )
        a4_expected_tolerance = max(
            a4_production_abs,
            source_mass * a4_production_rel
        )
        a4_expected_valid = (
            abs(a4_expected_error)
            <= a4_expected_tolerance
        )
        a4_check(
            "A.4.2",
            "Source mass preserved by service",
            a4_result["source_mass"] == source_mass
        )
        a4_check(
            "A.4.2",
            "Deposited mass preserved by service",
            a4_result["deposited_mass"] == deposited_mass
        )
        a4_check(
            "A.4.2",
            "Airborne mass preserved by service",
            a4_result["airborne_mass"] == airborne_mass
        )
        a4_check(
            "A.4.2",
            "Simulated mass matches independent sum",
            a4_close(
                a4_result["simulated_mass"],
                a4_expected_simulated
            )
        )
        a4_check(
            "A.4.2",
            "Mass residual matches independent formula",
            a4_close(
                a4_result["error"],
                a4_expected_error
            )
        )
        a4_check(
            "A.4.2",
            "Relative error matches independent formula",
            a4_close(
                a4_result["relative_error"],
                a4_expected_relative
            )
        )
        a4_check(
            "A.4.2",
            "Tolerance matches independent formula",
            a4_close(
                a4_result["tolerance"],
                a4_expected_tolerance
            )
        )
        a4_check(
            "A.4.2",
            "Mass validity matches independent condition",
            a4_result["valid"] == a4_expected_valid
        )
        a4_check(
            "A.4.2",
            "Actual mass balance valid",
            a4_result["valid"] is True
        )
        a4_check(
            "A.4.2",
            "Overall validity without grid validation",
            a4_result["valid_all"] is True
        )
        a4_closure = (
            a4_result["simulated_mass"]
            / source_mass * 100.0
        )
        a4_expected_closure = (
            a4_expected_simulated
            / source_mass * 100.0
        )
        a4_deposited_percent = (
            deposited_mass / source_mass * 100.0
        )
        a4_airborne_percent = (
            airborne_mass / source_mass * 100.0
        )
        a4_status_percent = math.fsum(
            (
                a4_deposited_percent,
                a4_airborne_percent
            )
        )
        a4_closure_error = abs(
            100.0 - a4_closure
        )
        a4_closure_tolerance = (
            a4_result["tolerance"]
            / source_mass * 100.0
        )
        a4_check(
            "A.4.3",
            "Closure matches independent formula",
            a4_close(
                a4_closure,
                a4_expected_closure
            )
        )
        a4_check(
            "A.4.3",
            "Closure matches deposited plus airborne percentage",
            a4_close(
                a4_closure,
                a4_status_percent
            )
        )
        a4_check(
            "A.4.3",
            "Closure finite and nonnegative",
            math.isfinite(a4_closure)
            and a4_closure >= 0
        )
        a4_check(
            "A.4.3",
            "Closure error matches relative mass error",
            a4_close(
                a4_closure_error,
                a4_result["relative_error"] * 100.0
            )
        )
        a4_check(
            "A.4.3",
            "Closure within production tolerance",
            a4_closure_error <= (
                a4_closure_tolerance + a4_abs_tol
            )
        )
        a4_check(
            "A.4.3",
            "Actual closure approximately 100 percent",
            a4_close(a4_closure, 100.0)
        )
        a4_scenarios = (
            (
                "Exact mass balance",
                1000.0, 700.0, 300.0, True
            ),
            (
                "All deposited",
                1000.0, 1000.0, 0.0, True
            ),
            (
                "All airborne",
                1000.0, 0.0, 1000.0, True
            ),
            (
                "Missing mass within tolerance",
                1000.0, 700.0, 299.9995, True
            ),
            (
                "Excess mass within tolerance",
                1000.0, 700.0, 300.0005, True
            ),
            (
                "Missing mass outside tolerance",
                1000.0, 700.0, 299.998, False
            ),
            (
                "Excess mass outside tolerance",
                1000.0, 700.0, 300.002, False
            ),
            (
                "All masses zero",
                0.0, 0.0, 0.0, True
            )
        )
        for name, src, dep, air, expected_valid in a4_scenarios:
            result = a4_service.validate(
                source_mass=src,
                deposited_mass=dep,
                airborne_mass=air
            )
            expected_simulated = math.fsum(
                (dep, air)
            )
            expected_error = (
                src - expected_simulated
            )
            expected_relative = (
                abs(expected_error)
                / max(src, a4_production_abs)
            )
            expected_tolerance = max(
                a4_production_abs,
                src * a4_production_rel
            )
            a4_check(
                "A.4.4",
                f"{name}: simulated mass",
                a4_close(
                    result["simulated_mass"],
                    expected_simulated
                )
            )
            a4_check(
                "A.4.4",
                f"{name}: signed residual",
                a4_close(
                    result["error"],
                    expected_error
                )
            )
            a4_check(
                "A.4.4",
                f"{name}: relative error",
                a4_close(
                    result["relative_error"],
                    expected_relative
                )
            )
            a4_check(
                "A.4.4",
                f"{name}: tolerance",
                a4_close(
                    result["tolerance"],
                    expected_tolerance
                )
            )
            a4_check(
                "A.4.4",
                f"{name}: expected validity",
                result["valid"] == expected_valid
            )
            a4_check(
                "A.4.4",
                f"{name}: overall validity",
                result["valid_all"] == expected_valid
            )
            a4_check(
                "A.4.4",
                f"{name}: grid validation not requested",
                result["grid_valid"] is None
                and result["grid_mass_error"] is None
                and result["grid_deposited_mass"] is None
            )
        for parameter in (
            "source_mass",
            "deposited_mass",
            "airborne_mass"
        ):
            for invalid in (
                -1.0,
                float("nan"),
                float("inf"),
                float("-inf")
            ):
                params = {
                    "source_mass": 1000.0,
                    "deposited_mass": 700.0,
                    "airborne_mass": 300.0
                }
                params[parameter] = invalid
                rejected = False
                try:
                    a4_service.validate(**params)
                except ValueError as exc:
                    rejected = True
                a4_check(
                    "A.4.5",
                    f"Reject {parameter}={invalid}",
                    rejected
                )
        for group in (
            "A.4.1",
            "A.4.2",
            "A.4.3",
            "A.4.4",
            "A.4.5"
        ):
            group_tests = [
                t for t in a4_tests
                if t[0] == group
            ]
            group_passed = sum(
                t[2] for t in group_tests
            )
        a4_failed = [
            (group, name)
            for group, name, passed in a4_tests
            if not passed
        ]
        if a4_failed:
            for group, name in a4_failed:
                pass
        else:
            pass
        a4_total = len(a4_tests)
        a4_passed = sum(t[2] for t in a4_tests)
        concentration = (
            self.concentration.accumulate(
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
        if concentration is not None:
            time_series = concentration.get("time_series") or []
            temporal_errors = 0
            mass_errors = 0
            release_errors = 0
            deposition_errors = 0
            max_mass_difference = 0.0
            previous_time = -math.inf
            for snapshot in time_series:
                t = float(snapshot["time"])
                if not math.isfinite(t) or t <= previous_time:
                    temporal_errors += 1
                if t < 0 or t > duration + 1e-9:
                    temporal_errors += 1
                previous_time = t
                expected_mass = 0.0
                for particle in trajectories:
                    states = particle.get("trajectory") or []
                    if not states:
                        continue
                    release_time = float(
                        particle.get("release_time", states[0]["time"])
                    )
                    if t + 1e-9 < release_time:
                        continue
                    deposition = particle.get("deposition") or {}
                    deposition_time = deposition.get("time")
                    if (
                        particle.get("status") == "deposited"
                        and deposition_time is not None
                        and float(deposition_time) <= t + 1e-9
                    ):
                        continue
                    if not any(
                        float(state["time"]) <= t + 1e-9
                        for state in states
                    ):
                        continue
                    expected_mass += float(particle.get("mass", 0.0))
                actual_mass = math.fsum(
                    float(cell.get("mass", 0.0))
                    for cell in snapshot.get("cells", [])
                )
                difference = abs(expected_mass - actual_mass)
                max_mass_difference = max(
                    max_mass_difference,
                    difference
                )
                if not math.isclose(
                    expected_mass,
                    actual_mass,
                    rel_tol=1e-12,
                    abs_tol=1e-6
                ):
                    mass_errors += 1
            for particle in trajectories:
                states = particle.get("trajectory") or []
                if not states:
                    continue
                release_time = float(
                    particle.get("release_time", states[0]["time"])
                )
                if float(states[0]["time"]) + 1e-9 < release_time:
                    release_errors += 1
                deposition = particle.get("deposition") or {}
                if particle.get("status") == "deposited":
                    deposition_time = deposition.get("time")
                    if deposition_time is None:
                        deposition_errors += 1
                    elif float(deposition_time) < release_time:
                        deposition_errors += 1
            overall_valid = all((
                len(time_series) > 0,
                temporal_errors == 0,
                mass_errors == 0,
                release_errors == 0,
                deposition_errors == 0
            ))
        if concentration:
            metadata = concentration.get("metadata") or {}
            time_series = concentration.get("time_series") or []
            resolution_valid = (
                abs(float(metadata.get("dlat", 0)) - 0.1) < 1e-12
                and abs(float(metadata.get("dlon", 0)) - 0.1) < 1e-12
                and abs(float(metadata.get("dz", 0)) - 500.0) < 1e-9
            )
            units_valid = metadata.get("units") == "kg/m3"
            if time_series:
                first = time_series[0]
                last = time_series[-1]
                first_cells = first.get("cells") or []
                last_cells = last.get("cells") or []
                first_mass = sum(
                    float(cell.get("mass", 0.0))
                    for cell in first_cells
                )
                last_mass = sum(
                    float(cell.get("mass", 0.0))
                    for cell in last_cells
                )
        if concentration is not None:
            from bisect import bisect_right
            from collections import defaultdict
            metadata = concentration["metadata"]
            origin_lat = float(metadata["origin_latitude"])
            origin_lon = float(metadata["origin_longitude"])
            dlat = float(metadata["dlat"])
            dlon = float(metadata["dlon"])
            dz = float(metadata["dz"])
            earth_radius = float(metadata["earth_radius"])
            spatial_errors = 0
            cell_mass_errors = 0
            volume_errors = 0
            concentration_errors = 0
            duplicate_cells = 0
            max_cell_mass_difference = 0.0
            checked_cells = 0
            prepared = []
            for particle in trajectories:
                states = sorted(
                    particle.get("trajectory") or [],
                    key=lambda state: float(state["time"])
                )
                if not states:
                    continue
                prepared.append({
                    "times": [float(state["time"]) for state in states],
                    "states": states,
                    "release_time": float(
                        particle.get("release_time", states[0]["time"])
                    ),
                    "deposition_time": (
                        float(particle["deposition"]["time"])
                        if particle.get("deposition")
                        and particle["deposition"].get("time") is not None
                        else None
                    ),
                    "status": particle.get("status"),
                    "mass": float(particle.get("mass", 0.0))
                })
            for snapshot in concentration["time_series"]:
                t = float(snapshot["time"])
                expected_cells = defaultdict(float)
                for particle in prepared:
                    if t + 1e-9 < particle["release_time"]:
                        continue
                    deposition_time = particle["deposition_time"]
                    if (
                        particle["status"] == "deposited"
                        and deposition_time is not None
                        and deposition_time <= t + 1e-9
                    ):
                        continue
                    index = bisect_right(
                        particle["times"], t + 1e-9
                    ) - 1
                    if index < 0:
                        continue
                    state = particle["states"][index]
                    lat = float(state["latitude"])
                    lon = float(state["longitude"])
                    alt = float(state["altitude"])
                    i = math.floor((lat - origin_lat) / dlat)
                    j = math.floor((lon - origin_lon) / dlon)
                    k = math.floor(max(alt, 0.0) / dz)
                    expected_cells[(i, j, k)] += particle["mass"]
                actual_cells = {}
                for cell in snapshot.get("cells", []):
                    key = (
                        int(cell["i"]),
                        int(cell["j"]),
                        int(cell["k"])
                    )
                    if key in actual_cells:
                        duplicate_cells += 1
                    actual_cells[key] = cell
                if set(expected_cells) != set(actual_cells):
                    spatial_errors += 1
                for key, cell in actual_cells.items():
                    checked_cells += 1
                    i, j, k = key
                    expected_lat = origin_lat + (i + 0.5) * dlat
                    expected_lon = origin_lon + (j + 0.5) * dlon
                    expected_alt = (k + 0.5) * dz
                    if not all((
                        math.isclose(cell["latitude"], expected_lat, abs_tol=1e-10),
                        math.isclose(cell["longitude"], expected_lon, abs_tol=1e-10),
                        math.isclose(cell["altitude"], expected_alt, abs_tol=1e-8)
                    )):
                        spatial_errors += 1
                    expected_mass = expected_cells.get(key, 0.0)
                    actual_mass = float(cell["mass"])
                    difference = abs(expected_mass - actual_mass)
                    max_cell_mass_difference = max(
                        max_cell_mass_difference,
                        difference
                    )
                    if not math.isclose(
                        expected_mass,
                        actual_mass,
                        rel_tol=1e-12,
                        abs_tol=1e-6
                    ):
                        cell_mass_errors += 1
                    phi = math.radians(expected_lat)
                    expected_volume = (
                        earth_radius ** 2
                        * abs(math.cos(phi))
                        * math.radians(dlat)
                        * math.radians(dlon)
                        * dz
                    )
                    actual_volume = float(cell["volume"])
                    if not (
                        math.isfinite(actual_volume)
                        and actual_volume > 0
                        and math.isclose(
                            actual_volume,
                            expected_volume,
                            rel_tol=1e-10,
                            abs_tol=1e-6
                        )
                    ):
                        volume_errors += 1
                    actual_concentration = float(cell["concentration"])
                    expected_concentration = (
                        actual_mass / actual_volume
                        if actual_volume > 0 else float("nan")
                    )
                    if not (
                        math.isfinite(actual_concentration)
                        and math.isclose(
                            actual_concentration,
                            expected_concentration,
                            rel_tol=1e-10,
                            abs_tol=1e-12
                        )
                    ):
                        concentration_errors += 1
            overall_valid = all((
                spatial_errors == 0,
                cell_mass_errors == 0,
                volume_errors == 0,
                concentration_errors == 0,
                duplicate_cells == 0,
                checked_cells > 0
            ))
        surface = (
            self.concentration.surface_deposition(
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
        deposition_grid = self.deposition_grid.accumulate(
            deposition_records
        )
        grid_mass = math.fsum(
            float(cell["mass"])
            for cell in deposition_grid["cells"]
        )
        expected_mass = math.fsum(
            float(p["mass"])
            for p in deposited
        )
        grid_valid = math.isclose(
            grid_mass,
            expected_mass,
            rel_tol=1e-12,
            abs_tol=1e-6
        )
        if surface is not None:
            cells = surface.get("cells") or []
            total_mass = float(surface.get("total_deposited_mass", 0.0))
            cell_mass = math.fsum(float(c.get("mass", 0.0)) for c in cells)
            expected_mass = math.fsum(
                float(p.get("mass", 0.0))
                for p in deposited
            )
            resolution_lat = float(surface.get("dlat", 0.0))
            resolution_lon = float(surface.get("dlon", 0.0))
            units = surface.get("units")
            tolerance = max(1e-6, abs(expected_mass) * 1e-12)
            mass_valid = (
                math.isclose(total_mass, expected_mass, rel_tol=1e-12, abs_tol=1e-6)
                and math.isclose(cell_mass, expected_mass, rel_tol=1e-12, abs_tol=1e-6)
            )
            units_valid = units == "kg/m2"
            area_valid = all(
                math.isfinite(float(c.get("area", 0.0)))
                and float(c.get("area", 0.0)) > 0
                for c in cells
            )
            density_valid = all(
                math.isclose(
                    float(c.get("deposition", 0.0)),
                    float(c.get("mass", 0.0)) / float(c.get("area", 1.0)),
                    rel_tol=1e-10,
                    abs_tol=1e-12
                )
                for c in cells
                if float(c.get("area", 0.0)) > 0
            )
            max_deposition = max(
                (float(c.get("deposition", 0.0)) for c in cells),
                default=0.0
            )
        spatial = (
            self.concentration.plume_metrics(
                eruption["mean_wind_speed"],
                duration,
                dlat=grid_size,
                dlon=grid_size,
                latitude=config.latitude
            )
            if self.concentration else None
        )
        trajectory_geojson = (
            self.geojson.trajectory_to_feature_collection(disp)
        )
        point_geojson = (
            self.geojson.points_to_feature_collection(disp)
        )
        deposition_geojson = (
            self.geojson.deposition_to_feature_collection(disp)
        )
        grid_geojson = self.geojson.grid_to_feature_collection(
            deposition_grid
        )
        features = grid_geojson.get("features", [])
        cells = deposition_grid.get("cells", [])
        cell_size = float(deposition_grid["cell_size"])
        geometry_errors = 0
        coordinate_errors = 0
        resolution_errors = 0
        density_errors = 0
        invalid_mass = 0
        geojson_masses = []
        geojson_particles = 0
        for feature in features:
            geometry = feature.get("geometry") or {}
            properties = feature.get("properties") or {}
            if geometry.get("type") != "Polygon":
                geometry_errors += 1
                continue
            rings = geometry.get("coordinates") or []
            if len(rings) != 1 or len(rings[0]) != 5:
                geometry_errors += 1
                continue
            ring = rings[0]
            if ring[0] != ring[-1]:
                geometry_errors += 1
            try:
                west = float(ring[0][0])
                south = float(ring[0][1])
                east = float(ring[1][0])
                north = float(ring[2][1])
                valid_rectangle = (
                    ring[1] == [east, south]
                    and ring[2] == [east, north]
                    and ring[3] == [west, north]
                    and west < east
                    and south < north
                )
                if not valid_rectangle:
                    geometry_errors += 1
                if not all(
                    math.isfinite(value)
                    for value in (west, south, east, north)
                ):
                    coordinate_errors += 1
                if not (
                    -180 <= west <= 180
                    and -180 <= east <= 180
                    and -90 <= south <= 90
                    and -90 <= north <= 90
                ):
                    coordinate_errors += 1
                if not (
                    math.isclose(east - west, cell_size, abs_tol=1e-10)
                    and math.isclose(north - south, cell_size, abs_tol=1e-10)
                ):
                    resolution_errors += 1
                mass = float(properties.get("mass", 0.0))
                area = float(properties.get("area", 0.0))
                density = float(properties.get("deposition_density", 0.0))
                if not math.isfinite(mass) or mass < 0:
                    invalid_mass += 1
                else:
                    geojson_masses.append(mass)
                if not (
                    math.isfinite(area)
                    and area > 0
                    and math.isfinite(density)
                    and math.isclose(
                        density,
                        mass / area,
                        rel_tol=1e-10,
                        abs_tol=1e-12
                    )
                ):
                    density_errors += 1
                geojson_particles += int(
                    properties.get("particle_count", 0)
                )
            except (TypeError, ValueError, IndexError, KeyError):
                geometry_errors += 1
        geojson_mass = math.fsum(geojson_masses)
        expected_mass = math.fsum(
            float(p.get("mass", 0.0))
            for p in deposited
        )
        mass_valid = (
            invalid_mass == 0
            and math.isclose(
                geojson_mass,
                expected_mass,
                rel_tol=1e-12,
                abs_tol=1e-6
            )
        )
        count_valid = len(features) == len(cells)
        particle_count_valid = geojson_particles == len(deposited)
        overall_valid = all((
            grid_geojson.get("type") == "FeatureCollection",
            count_valid,
            particle_count_valid,
            mass_valid,
            geometry_errors == 0,
            coordinate_errors == 0,
            resolution_errors == 0,
            density_errors == 0
        ))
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
        import json
        from collections import Counter
        c3_tests = []
        c3_rel_tol = 1e-10
        c3_abs_tol = 1e-6
        def c3_close(a, b):
            return math.isclose(
                float(a),
                float(b),
                rel_tol=c3_rel_tol,
                abs_tol=c3_abs_tol
            )
        def c3_check(group, name, condition):
            passed = bool(condition)
            c3_tests.append((group, name, passed))
        def c3_mass(items):
            return math.fsum(
                float(item["mass"])
                for item in items
            )
        c3_mb = result["mass_balance"]
        c3_source = result["particles"]["groups"]
        c3_trajectories = result["dispersion"]["trajectories"]
        c3_air = result["concentration"]
        c3_dep = result["deposition_grid"]
        c3_surface = result["surface_deposition"]
        c3_spatial = result["spatial_analysis"]
        c3_counts = Counter(
            p["status"]
            for p in c3_trajectories
        )
        c3_active = [
            p for p in c3_trajectories
            if p["status"] == "active"
        ]
        c3_deposited = [
            p for p in c3_trajectories
            if p["status"] == "deposited"
        ]
        c3_source_mass = c3_mass(c3_source)
        c3_active_mass = c3_mass(c3_active)
        c3_deposited_mass = c3_mass(c3_deposited)
        c3_mechanisms = {
            mechanism: math.fsum(
                float(p["mass"])
                for p in c3_deposited
                if (p.get("deposition") or {}).get(
                    "mechanism"
                ) == mechanism
            )
            for mechanism in (
                "gravitational",
                "dry",
                "wet"
            )
        }
        c3_required = {
            "config",
            "meteorology",
            "location",
            "atmospheric",
            "eruption",
            "particle_summary",
            "particles",
            "dispersion",
            "concentration",
            "surface_deposition",
            "deposition_grid",
            "spatial_analysis",
            "mass_balance",
            "geojson"
        }
        for key in sorted(c3_required):
            c3_check(
                "C.3.1",
                f"Result contains {key}",
                key in result
                and result[key] is not None
            )
        c3_source_ids = {
            p["particle_id"]
            for p in c3_source
        }
        c3_result_ids = {
            p["particle_id"]
            for p in c3_trajectories
        }
        c3_particle_checks = {
            "Source particle count":
                result["particles"]["total"]
                == len(c3_source),
            "Dispersion particle count":
                result["dispersion"]["particle_count"]
                == len(c3_trajectories),
            "Source and result count":
                len(c3_source) == len(c3_trajectories),
            "Unique source particle IDs":
                len(c3_source_ids) == len(c3_source),
            "Unique result particle IDs":
                len(c3_result_ids) == len(c3_trajectories),
            "Source and result IDs":
                c3_source_ids == c3_result_ids,
            "Mass balance total count":
                c3_mb["total_particles"]
                == len(c3_trajectories),
            "Deposited count":
                c3_mb["deposited_particles"]
                == len(c3_deposited),
            "Active count":
                c3_mb["active_particles"]
                == len(c3_active),
            "No unclassified particles":
                c3_mb["unclassified_particles"] == 0,
            "Particle status closure":
                len(c3_active) + len(c3_deposited)
                == len(c3_trajectories),
            "Valid deposition records":
                all(
                    p.get("deposition")
                    for p in c3_deposited
                )
        }
        for name, condition in c3_particle_checks.items():
            c3_check("C.3.2", name, condition)
        c3_residual = c3_source_mass - math.fsum((
            c3_deposited_mass,
            c3_active_mass
        ))
        c3_closure = (
            math.fsum((
                c3_deposited_mass,
                c3_active_mass
            )) / c3_source_mass * 100.0
            if c3_source_mass > 0.0
            else 100.0
        )
        c3_mass_checks = {
            "Eruption source mass":
                c3_close(
                    result["eruption"]["total_mass"],
                    c3_source_mass
                ),
            "Reported source mass":
                c3_close(
                    c3_mb["source_mass_kg"],
                    c3_source_mass
                ),
            "Reported deposited mass":
                c3_close(
                    c3_mb["deposited_mass_kg"],
                    c3_deposited_mass
                ),
            "Reported airborne mass":
                c3_close(
                    c3_mb["airborne_mass_kg"],
                    c3_active_mass
                ),
            "Unclassified mass zero":
                c3_close(
                    c3_mb["unclassified_mass_kg"],
                    0.0
                ),
            "Particle mass conservation":
                c3_close(
                    c3_mass(c3_trajectories),
                    c3_source_mass
                ),
            "Mass residual tolerance":
                abs(c3_residual) <= max(
                    c3_abs_tol,
                    c3_source_mass * c3_rel_tol
                ),
            "Reported residual tolerance":
                abs(c3_mb["residual_kg"]) <= max(
                    c3_abs_tol,
                    c3_source_mass * c3_rel_tol
                ),
            "Reported total residual tolerance":
                abs(c3_mb["total_residual_kg"]) <= max(
                    c3_abs_tol,
                    c3_source_mass * c3_rel_tol
                ),
            "Closure 100 percent":
                c3_close(c3_closure, 100.0),
            "Reported closure":
                c3_close(
                    c3_mb["closure_percent"],
                    c3_closure
                ),
            "Reported total closure":
                c3_close(
                    c3_mb["total_closure_percent"],
                    c3_closure
                ),
            "Mechanism mass closure":
                c3_close(
                    math.fsum(c3_mechanisms.values()),
                    c3_deposited_mass
                )
        }
        for name, condition in c3_mass_checks.items():
            c3_check("C.3.3", name, condition)
        for mechanism, mass in c3_mechanisms.items():
            c3_check(
                "C.3.3",
                f"{mechanism} mass",
                c3_close(
                    c3_mb[
                        "deposition_mechanism_mass_kg"
                    ].get(mechanism, 0.0),
                    mass
                )
            )
        c3_air_cells = list(
            c3_air["grid"].values()
        )
        c3_air_grid_mass = c3_mass(c3_air_cells)
        c3_air_reconstructed = math.fsum(
            float(cell["concentration"])
            * float(cell["volume"])
            for cell in c3_air_cells
        )
        c3_peak_concentration = max(
            (
                float(cell["concentration"])
                for snapshot in c3_air["time_series"]
                for cell in snapshot["cells"]
            ),
            default=0.0
        )
        c3_air_checks = {
            "Air grid mass":
                c3_close(
                    c3_air_grid_mass,
                    c3_active_mass
                ),
            "Air reconstruction C*V":
                c3_close(
                    c3_air_reconstructed,
                    c3_active_mass
                ),
            "Air cell count":
                c3_air["cell_count"]
                == len(c3_air_cells),
            "Maximum concentration":
                c3_close(
                    c3_air["max_concentration"],
                    c3_peak_concentration
                ),
            "Valid cell volume":
                all(
                    math.isfinite(float(c["volume"]))
                    and float(c["volume"]) > 0.0
                    for c in c3_air_cells
                ),
            "Valid concentration":
                all(
                    math.isfinite(float(c["concentration"]))
                    and float(c["concentration"]) >= 0.0
                    for c in c3_air_cells
                ),
            "Horizontal resolution":
                c3_close(
                    result["config"]["grid_size"],
                    0.1
                ),
            "Vertical resolution":
                c3_close(
                    result["config"]["vertical_resolution"],
                    500.0
                )
        }
        for name, condition in c3_air_checks.items():
            c3_check("C.3.4", name, condition)
        c3_dep_cells = c3_dep["cells"]
        c3_surface_cells = c3_surface["cells"]
        c3_dep_grid_mass = c3_mass(c3_dep_cells)
        c3_dep_reconstructed = math.fsum(
            float(c["deposition_density"])
            * float(c["area"])
            for c in c3_dep_cells
        )
        c3_surface_mass = c3_mass(c3_surface_cells)
        c3_surface_reconstructed = math.fsum(
            float(c["deposition"])
            * float(c["area"])
            for c in c3_surface_cells
        )
        c3_features = result["geojson"][
            "deposition_grid"
        ]["features"]
        c3_geojson_mass = math.fsum(
            float(feature["properties"]["mass"])
            for feature in c3_features
        )
        c3_combined_mass = math.fsum((
            c3_dep_reconstructed,
            c3_air_reconstructed
        ))
        c3_dep_checks = {
            "Deposition grid mass":
                c3_close(
                    c3_dep_grid_mass,
                    c3_deposited_mass
                ),
            "Reported deposition grid mass":
                c3_close(
                    c3_dep["total_deposited_mass"],
                    c3_deposited_mass
                ),
            "Deposition reconstruction D*A":
                c3_close(
                    c3_dep_reconstructed,
                    c3_deposited_mass
                ),
            "Surface deposition mass":
                c3_close(
                    c3_surface_mass,
                    c3_deposited_mass
                ),
            "Surface reconstruction D*A":
                c3_close(
                    c3_surface_reconstructed,
                    c3_deposited_mass
                ),
            "Reported surface deposition mass":
                c3_close(
                    c3_surface["total_deposited_mass"],
                    c3_deposited_mass
                ),
            "Deposition grid particle count":
                sum(
                    int(c["particle_count"])
                    for c in c3_dep_cells
                ) == len(c3_deposited),
            "Surface particle count":
                sum(
                    int(c["particle_count"])
                    for c in c3_surface_cells
                ) == len(c3_deposited),
            "GeoJSON feature count":
                len(c3_features) == len(c3_dep_cells),
            "GeoJSON deposition mass":
                c3_close(
                    c3_geojson_mass,
                    c3_deposited_mass
                ),
            "GeoJSON particle count":
                sum(
                    int(f["properties"]["particle_count"])
                    for f in c3_features
                ) == len(c3_deposited),
            "Deposition grid resolution":
                c3_close(
                    c3_dep["cell_size"],
                    0.01
                ),
            "Combined grid conservation":
                c3_close(
                    c3_combined_mass,
                    c3_source_mass
                )
        }
        for name, condition in c3_dep_checks.items():
            c3_check("C.3.5", name, condition)
        c3_wind = float(
            result["eruption"]["mean_wind_speed"]
        )
        c3_duration = float(
            result["dispersion"]["duration"]
        )
        c3_length = c3_wind * c3_duration / 1000.0
        c3_width = float(
            c3_spatial["plume_width_km"]
        )
        c3_footprint = c3_length * c3_width
        c3_resolution = float(
            result["config"]["grid_size"]
        )
        c3_latitude = float(
            result["location"]["latitude"]
        )
        c3_cell_area = (
            6371000.0 ** 2
            * math.cos(math.radians(c3_latitude))
            * math.radians(c3_resolution) ** 2
            / 1e6
        )
        c3_estimated_cells = (
            c3_footprint / c3_cell_area
        )
        c3_summary_checks = {
            "Mean wind finite nonnegative":
                math.isfinite(c3_wind)
                and c3_wind >= 0.0,
            "Plume length":
                c3_close(
                    c3_spatial["plume_length_km"],
                    c3_length
                ),
            "Plume width":
                c3_close(c3_width, 20.0),
            "Plume footprint":
                c3_close(
                    c3_spatial["footprint_km2"],
                    c3_footprint
                ),
            "Estimated affected cells":
                c3_close(
                    c3_spatial["estimated_affected_cells"],
                    c3_estimated_cells
                ),
            "Simulation timestep":
                c3_close(
                    result["config"]["timestep"],
                    result["dispersion"]["dt"]
                ),
            "Timestep source":
                result["config"]["timestep_source"]
                == "M6_LAGRANGIAN",
            "Valid simulation duration":
                math.isfinite(c3_duration)
                and c3_duration > 0.0
        }
        for name, condition in c3_summary_checks.items():
            c3_check("C.3.6", name, condition)
        c3_json_valid = False
        c3_decoded = {}
        c3_json_size = 0
        try:
            c3_encoded = json.dumps(
                result,
                allow_nan=False
            )
            c3_decoded = json.loads(c3_encoded)
            c3_json_size = len(c3_encoded.encode("utf-8"))
            c3_json_valid = True
        except (TypeError, ValueError, OverflowError) as exc:
            pass
        c3_check(
            "C.3.7",
            "JSON serialization",
            c3_json_valid
        )
        c3_check(
            "C.3.7",
            "JSON result structure",
            c3_json_valid
            and set(c3_decoded) == set(result)
        )
        c3_check(
            "C.3.7",
            "JSON mass balance preserved",
            c3_json_valid
            and c3_decoded["mass_balance"] == c3_mb
        )
        c3_check(
            "C.3.7",
            "JSON particle count preserved",
            c3_json_valid
            and len(
                c3_decoded["dispersion"]["trajectories"]
            ) == len(c3_trajectories)
        )
        c3_check(
            "C.3.7",
            "JSON deposition grid preserved",
            c3_json_valid
            and c3_decoded["deposition_grid"] == c3_dep
        )
        c3_check(
            "C.3.7",
            "JSON concentration grid preserved",
            c3_json_valid
            and c3_decoded["concentration"]["grid"]
            == c3_air["grid"]
        )
        c3_expected = {
            "C.3.1": 14,
            "C.3.2": 12,
            "C.3.3": 16,
            "C.3.4": 8,
            "C.3.5": 13,
            "C.3.6": 8,
            "C.3.7": 6
        }
        c3_groups = Counter(
            group
            for group, name, passed in c3_tests
        )
        c3_passed_groups = Counter(
            group
            for group, name, passed in c3_tests
            if passed
        )
        for group, expected in c3_expected.items():
            actual = c3_groups[group]
            passed = c3_passed_groups[group]
        c3_total = len(c3_tests)
        c3_passed = sum(
            passed
            for group, name, passed in c3_tests
        )
        c3_failed = c3_total - c3_passed
        c3_count_valid = (
            dict(c3_groups) == c3_expected
            and c3_total == sum(c3_expected.values())
        )
        c3_final_pass = (
            c3_failed == 0
            and c3_count_valid
        )
        if c3_failed:
            for group, name, passed in c3_tests:
                if not passed:
                    pass
        else:
            pass
        return result
    def close(self):
        if self.landcover:
            self.landcover.close()
        if self.terrain:
            self.terrain.close()
