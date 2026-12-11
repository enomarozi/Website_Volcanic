
import math
from bisect import bisect_left, bisect_right


class ConcentrationService:
    def __init__(self, earth_radius=6.371e6, default_dz=500.0):
        self.earth_radius = float(earth_radius)
        self.default_dz = float(default_dz)

        if not all(
            math.isfinite(x) and x > 0
            for x in (self.earth_radius, self.default_dz)
        ):
            raise ValueError("Earth radius and vertical resolution must be finite and positive.")

    def cell_area(self, latitude, dlat=0.1, dlon=0.1):
        latitude = float(latitude)
        dlat = float(dlat)
        dlon = float(dlon)

        if not math.isfinite(latitude) or not -90.0 < latitude < 90.0:
            raise ValueError("Latitude must be finite and between -90 and 90 degrees.")

        if not all(
            math.isfinite(x) and x > 0
            for x in (dlat, dlon)
        ):
            raise ValueError("Grid resolution must be finite and positive.")

        if abs(latitude) + dlat / 2.0 > 90.0 or dlon > 360.0:
            raise ValueError("Grid boundaries exceed geographic limits.")

        phi = math.radians(latitude)
        dphi = math.radians(dlat)
        dlambda = math.radians(dlon)

        return (
            self.earth_radius ** 2
            * abs(math.cos(phi))
            * dphi
            * dlambda
        )

    def cell_volume(self, latitude, dlat=0.25, dlon=0.25, dz=None):
        dz = self.default_dz if dz is None else float(dz)

        if not math.isfinite(dz) or dz <= 0:
            raise ValueError("Vertical grid size must be finite and positive.")

        return self.cell_area(latitude, dlat, dlon) * dz

    def grid_index(
        self,
        latitude,
        longitude,
        altitude,
        origin_latitude,
        origin_longitude,
        dlat=0.1,
        dlon=0.1,
        dz=None
    ):
        dz = self.default_dz if dz is None else float(dz)

        if min(dlat, dlon, dz) <= 0:
            raise ValueError("Grid resolutions must be positive.")

        return (
            math.floor((float(latitude) - float(origin_latitude)) / dlat),
            math.floor((float(longitude) - float(origin_longitude)) / dlon),
            math.floor(max(float(altitude), 0.0) / dz)
        )

    def accumulate(
        self,
        trajectories,
        origin_latitude=None,
        origin_longitude=None,
        dlat=0.1,
        dlon=0.1,
        dz=None,
        active_only=True
    ):
        dlat = float(dlat)
        dlon = float(dlon)
        dz = self.default_dz if dz is None else float(dz)

        if not all(
            math.isfinite(x) and x > 0
            for x in (dlat, dlon, dz)
        ):
            raise ValueError("Grid resolutions must be finite and positive.")

        empty = {
            "time_series": [],
            "grid": {},
            "metadata": {},
            "max_concentration": 0.0,
            "cell_count": 0,
            "grid_size": dlat
        }

        if not trajectories:
            return empty

        valid = [
            p for p in trajectories
            if p.get("trajectory")
        ]

        if not valid:
            return empty

        if origin_latitude is None:
            origin_latitude = min(
                float(p["trajectory"][0]["latitude"])
                for p in valid
            )

        if origin_longitude is None:
            origin_longitude = min(
                float(p["trajectory"][0]["longitude"])
                for p in valid
            )

        origin_latitude = float(origin_latitude)
        origin_longitude = float(origin_longitude)


        prepared = []
        all_times = set()

        for particle in valid:
            states = sorted(
                particle["trajectory"],
                key=lambda s: float(s["time"])
            )

            state_times = [
                float(state["time"])
                for state in states
            ]

            if any(
                not math.isfinite(t)
                for t in state_times
            ):
                raise ValueError("Invalid trajectory time.")

            release_time = float(
                particle.get("release_time", state_times[0])
            )

            if not math.isfinite(release_time):
                raise ValueError("Invalid particle release time.")

            deposition = particle.get("deposition") or {}
            deposition_time = deposition.get("time")

            if deposition_time is not None:
                deposition_time = float(deposition_time)

            mass = float(particle.get("mass", 0.0))

            if not math.isfinite(mass) or mass < 0:
                raise ValueError("Invalid particle mass.")

            prepared.append({
                "states": states,
                "times": state_times,
                "release_time": release_time,
                "deposition_time": deposition_time,
                "status": particle.get("status"),
                "mass": mass
            })

            all_times.update(state_times)

        times = sorted(all_times)


        series = []
        final_grid = {}
        max_concentration = 0.0
        max_cells = 0

        volume_cache = {}
        cell_value_cache = {}

        # Preserve the exact original time tolerance.
        cutoffs = [t + 1e-9 for t in times]

        snapshot_count = len(times)

        events = {}

        masses = [
            particle["mass"]
            for particle in prepared
        ]

        grid_index = self.grid_index


        # ==========================================
        # BUILD PARTICLE EVENTS
        # ==========================================

        for pid, particle in enumerate(prepared):

            state_times = particle["times"]
            states = particle["states"]

            first_snapshot = bisect_left(
                cutoffs,
                particle["release_time"]
            )

            first_snapshot = max(
                first_snapshot,
                bisect_left(
                    cutoffs,
                    state_times[0]
                )
            )

            last_snapshot = snapshot_count

            deposition_time = particle["deposition_time"]

            if (
                active_only
                and particle["status"] == "deposited"
                and deposition_time is not None
                and not math.isnan(deposition_time)
            ):

                last_snapshot = bisect_left(
                    cutoffs,
                    deposition_time
                )

            if first_snapshot >= last_snapshot:
                continue


            # Select the same state as the original
            # bisect_right / cursor algorithm.

            index = bisect_right(
                state_times,
                cutoffs[first_snapshot]
            ) - 1

            current_snapshot = first_snapshot
            previous_key = None


            while current_snapshot < last_snapshot:

                state = states[index]

                key = grid_index(
                    state["latitude"],
                    state["longitude"],
                    state["altitude"],
                    origin_latitude,
                    origin_longitude,
                    dlat,
                    dlon,
                    dz
                )

                if key != previous_key:

                    events.setdefault(
                        current_snapshot, []
                    ).append(
                        (pid, key)
                    )

                    previous_key = key


                next_index = index + 1

                if next_index >= len(state_times):
                    break

                next_snapshot = bisect_left(
                    cutoffs,
                    state_times[next_index],
                    lo=current_snapshot + 1
                )

                if next_snapshot >= last_snapshot:
                    break

                current_snapshot = next_snapshot

                index = bisect_right(
                    state_times,
                    cutoffs[current_snapshot],
                    lo=next_index
                ) - 1


            # Remove deposited particles at exactly
            # the same snapshot as the original.

            if last_snapshot < snapshot_count:

                events.setdefault(
                    last_snapshot, []
                ).append(
                    (pid, None)
                )


        # ==========================================
        # ACTIVE GRID MEMBERSHIP
        # ==========================================

        memberships = {}
        particle_cells = {}

        cell_masses = {}
        first_members = {}



        # ==========================================
        # PROCESS SNAPSHOTS
        # ==========================================

        for snapshot_index, t in enumerate(times):

            changed = set()

            for pid, new_key in events.pop(
                snapshot_index, ()
            ):


                old_key = particle_cells.get(pid)

                if old_key == new_key:
                    continue


                # Remove previous membership.

                if old_key is not None:

                    members = memberships[old_key]

                    members.remove(pid)

                    changed.add(old_key)

                    if not members:
                        del memberships[old_key]


                # Add new membership.

                if new_key is None:

                    particle_cells.pop(pid, None)

                else:

                    memberships.setdefault(
                        new_key, set()
                    ).add(pid)

                    particle_cells[pid] = new_key

                    changed.add(new_key)


            # ======================================
            # RECOMPUTE ONLY CHANGED CELLS
            # ======================================

            for key in changed:

                cell_value_cache.pop(key, None)

                members = memberships.get(key)

                if not members:

                    cell_masses.pop(key, None)
                    first_members.pop(key, None)

                    continue


                # Preserve original particle order.
                ordered_members = sorted(members)

                mass = 0.0

                for pid in ordered_members:

                    # Same floating-point addition
                    # order as the original algorithm.
                    mass = mass + masses[pid]


                cell_masses[key] = mass

                first_members[key] = ordered_members[0]



            # Preserve original dictionary insertion
            # order, based on the first particle
            # encountered in each grid cell.

            cells = {
                key: cell_masses[key]
                for key in sorted(
                    cell_masses,
                    key=first_members.__getitem__
                )
            }

            output = []

            is_final_snapshot = (
                snapshot_index == snapshot_count - 1
            )

            snapshot = {} if is_final_snapshot else None

            for (i, j, k), mass in cells.items():

                key = (i, j, k)
                cached = cell_value_cache.get(key)

                if cached is None:

                    lat = origin_latitude + (i + 0.5) * dlat
                    lon = origin_longitude + (j + 0.5) * dlon

                    volume = volume_cache.get(i)

                    if volume is None:
                        volume = self.cell_volume(
                            lat, dlat, dlon, dz
                        )

                        volume_cache[i] = volume

                    concentration = mass / volume
                    altitude = (k + 0.5) * dz

                    cached = (
                        lat,
                        lon,
                        altitude,
                        volume,
                        concentration
                    )

                    cell_value_cache[key] = cached

                else:

                    (
                        lat,
                        lon,
                        altitude,
                        volume,
                        concentration
                    ) = cached

                item = {
                    "i": i,
                    "j": j,
                    "k": k,
                    "latitude": lat,
                    "longitude": lon,
                    "altitude": altitude,
                    "mass": mass,
                    "volume": volume,
                    "concentration": concentration
                }

                output.append(item)

                if is_final_snapshot:

                    snapshot[str((i, j, k))] = {
                        "mass": mass,
                        "volume": volume,
                        "concentration": concentration
                    }

                max_concentration = max(
                    max_concentration,
                    concentration
                )

            max_cells = max(max_cells, len(output))

            series.append({
                "time": t,
                "cells": output
            })

            if is_final_snapshot:
                final_grid = snapshot




        return {
            "time_series": series,
            "grid": final_grid,
            "max_concentration": max_concentration,
            "cell_count": len(final_grid),
            "grid_size": dlat,
            "metadata": {
                "origin_latitude": origin_latitude,
                "origin_longitude": origin_longitude,
                "dlat": dlat,
                "dlon": dlon,
                "dz": dz,
                "earth_radius": self.earth_radius,
                "units": "kg/m3",
                "grid_represents": "last available time snapshot",
                "max_cells_per_snapshot": max_cells
            }
        }

    def surface_deposition(
        self,
        deposited_particles,
        dlat=0.1,
        dlon=0.1,
        origin_latitude=0.0,
        origin_longitude=0.0
    ):
        dlat = float(dlat)
        dlon = float(dlon)

        if dlat <= 0 or dlon <= 0:
            raise ValueError("Grid resolutions must be positive.")

        cells = {}

        for particle in deposited_particles:
            deposition = particle.get("deposition")

            if not deposition:
                continue

            lat = float(deposition["latitude"])
            lon = float(deposition["longitude"])

            i = math.floor(
                (lat - float(origin_latitude)) / dlat
            )
            j = math.floor(
                (lon - float(origin_longitude)) / dlon
            )

            key = (i, j)

            if key not in cells:
                cells[key] = {
                    "i": i,
                    "j": j,
                    "mass": 0.0,
                    "latitude": float(origin_latitude) + (i + 0.5) * dlat,
                    "longitude": float(origin_longitude) + (j + 0.5) * dlon,
                    "particle_count": 0
                }

            mass = float(
                deposition.get(
                    "mass",
                    particle.get("mass", 0.0)
                )
            )

            cells[key]["mass"] += mass
            cells[key]["particle_count"] += 1

        for cell in cells.values():
            area = self.cell_area(
                cell["latitude"],
                dlat,
                dlon
            )

            cell["area"] = area
            cell["deposition"] = cell["mass"] / area

        values = list(cells.values())

        return {
            "cells": values,
            "total_deposited_mass": math.fsum(
                cell["mass"] for cell in values
            ),
            "cell_count": len(values),
            "units": "kg/m2",
            "dlat": dlat,
            "dlon": dlon
        }

    def plume_metrics(
        self,
        mean_wind_speed,
        duration,
        plume_width_km=20.0,
        dlat=0.1,
        dlon=0.1,
        latitude=0.0
    ):
        mean_wind_speed = float(mean_wind_speed)
        duration = float(duration)

        if not math.isfinite(mean_wind_speed) or mean_wind_speed < 0.0:
            raise ValueError("Mean wind speed must be finite and non-negative.")

        if not math.isfinite(duration) or duration < 0.0:
            raise ValueError("Duration must be finite and non-negative.")

        length_km = mean_wind_speed * duration / 1000.0

        plume_width_km = float(plume_width_km)

        if not math.isfinite(plume_width_km) or plume_width_km < 0.0:
            raise ValueError("Plume width must be finite and non-negative.")

        footprint_km2 = length_km * plume_width_km

        cell_km2 = (
            self.cell_area(latitude, dlat, dlon)
            / 1e6
        )

        return {
            "plume_length_km": length_km,
            "plume_width_km": plume_width_km,
            "footprint_km2": footprint_km2,
            "cell_area_km2": cell_km2,
            "estimated_affected_cells": (
                footprint_km2 / cell_km2
                if cell_km2 else 0.0
            )
        }
