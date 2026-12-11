from app.services.execution_timer import execution_timer, execution_info
import os
import math
import logging
import multiprocessing as mp

from concurrent.futures import ProcessPoolExecutor
from multiprocessing.util import Finalize

import numpy as np

from app.services.dispersion import DispersionService
from app.services.meteorology import MeteorologyService
from app.services.particle_simulation import ParticleSimulationService
from app.services.terrain_service import TerrainService
from app.services.landcover import LandCoverService
from app.services.surface_meteorology import SurfaceMeteorologyService


logger = logging.getLogger(__name__)

_ENGINE = None
_FINALIZER = None

MASTER_SEED = 42
MAX_WORKERS = 11
MIN_PARTICLES_PER_WORKER = 100
CHUNKS_PER_WORKER = 4


def close_worker():
    global _ENGINE

    if _ENGINE is None:
        return

    for resource in (
        _ENGINE.landcover,
        _ENGINE.terrain,
        _ENGINE.surface_meteorology,
        _ENGINE.meteorology
    ):
        if resource is not None:
            close = getattr(resource, "close", None)

            if callable(close):
                try:
                    close()
                except Exception:
                    logger.exception(
                        "Worker resource cleanup failed"
                    )

    _ENGINE = None


def initialize_worker(config):
    global _ENGINE, _FINALIZER

    meteorology = MeteorologyService(
        config["meteorology_file"]
    )

    surface = None
    terrain = None
    landcover = None

    try:
        meteorology.load()

        if config["surface"] is not None:
            surface = SurfaceMeteorologyService(
                config["surface"]["instant_file"],
                config["surface"]["accum_file"]
            )
            surface.load()

        terrain = TerrainService(
            **config["terrain"]
        )

        if config["landcover"] is not None:
            landcover = LandCoverService(
                **config["landcover"],
                terrain=terrain
            )

        turbulence = config["turbulence"]
        deposition = config["deposition"]

        particle_simulation = ParticleSimulationService(
            meteorology=meteorology,
            turbulence=turbulence,
            particle=config["particle"]
        )

        _ENGINE = DispersionService(
            particle_simulation=particle_simulation,
            meteorology=meteorology,
            deposition=deposition,
            turbulence=turbulence,
            surface_meteorology=surface,
            landcover=landcover,
            terrain=terrain
        )

        _ENGINE.precipitation_source = (
            config["precipitation_source"]
        )

        _ENGINE.precipitation_rate = (
            config["precipitation_rate"]
        )

        _ENGINE.imerg_precipitation = (
            config["imerg_precipitation"]
        )

        _FINALIZER = Finalize(
            None,
            close_worker,
            exitpriority=10
        )

    except BaseException:
        for resource in (
            landcover,
            terrain,
            surface,
            meteorology
        ):
            if resource is not None:
                close = getattr(resource, "close", None)

                if callable(close):
                    try:
                        close()
                    except Exception:
                        logger.exception(
                            "Initialization cleanup failed"
                        )

        raise


def simulate_chunk(payload):

    indexed_particles, arguments, seed = payload

    if not indexed_particles:
        raise ValueError("Worker chunk tidak boleh kosong.")

    indices = [
        index
        for index, _ in indexed_particles
    ]

    particles = [
        particle
        for _, particle in indexed_particles
    ]

    def particle_rng_factory(local_index):

        global_index = indices[local_index]

        sequence = np.random.SeedSequence(
            [seed, global_index]
        )

        return np.random.default_rng(sequence)

    result = _ENGINE.simulate(
        particles=particles,
        particle_rng_factory=particle_rng_factory,
        **arguments
    )

    trajectories = result["trajectories"]

    if len(trajectories) != len(particles):
        raise RuntimeError(
            "Invalid worker trajectory count"
        )

    metadata = {
        key: value
        for key, value in result.items()
        if key not in (
            "trajectories",
            "particle_count",
            "total_particles"
        )
    }

    return {
        "metadata": metadata,
        "trajectories": trajectories
    }


class ParallelDispersionService(DispersionService):

    def _worker_count(self, particle_count):

        cpu_count = (
            os.process_cpu_count() or 1
        )

        cpu_limit = max(
            1,
            cpu_count - 1
        )

        requested = int(
            os.environ.get(
                "VOLCANIC_WORKERS",
                str(MAX_WORKERS)
            )
        )

        if requested < 1:
            raise ValueError(
                "VOLCANIC_WORKERS must be positive"
            )

        particle_limit = max(
            1,
            particle_count // MIN_PARTICLES_PER_WORKER
        )

        return max(
            1,
            min(
                requested,
                MAX_WORKERS,
                cpu_limit,
                particle_limit
            )
        )

    def _worker_config(self):

        if self.terrain is None:
            raise RuntimeError(
                "TerrainService wajib tersedia."
            )

        surface = None
        landcover = None

        if self.surface_meteorology is not None:
            surface = {
                "instant_file": str(
                    self.surface_meteorology.instant_file.resolve()
                ),
                "accum_file": str(
                    self.surface_meteorology.accum_file.resolve()
                )
            }

        if self.landcover is not None:
            landcover = {
                "data_dir": str(
                    self.landcover.data_dir
                ),
                "timeout": self.landcover.timeout
            }

        return {
            "meteorology_file": str(
                self.meteorology.file_path.resolve()
            ),
            "surface": surface,
            "terrain": {
                "data_dir": str(
                    self.terrain.data_dir
                ),
                "max_open_datasets": (
                    self.terrain.max_open_datasets
                ),
                "timeout": self.terrain.timeout
            },
            "landcover": landcover,
            "turbulence": self.turbulence,
            "deposition": self.deposition,
            "particle": self.particle_simulation.particle,
            "precipitation_source": getattr(
                self,
                "precipitation_source",
                "none"
            ),
            "precipitation_rate": getattr(
                self,
                "precipitation_rate",
                None
            ),
            "imerg_precipitation": (
                self.imerg_precipitation
            )
        }

    def _simulate_serial_candidate(
        self,
        particles,
        arguments,
        seed
    ):

        def particle_rng_factory(index):

            sequence = np.random.SeedSequence(
                [seed, index]
            )

            return np.random.default_rng(sequence)

        return super().simulate(
            particles=particles,
            particle_rng_factory=particle_rng_factory,
            **arguments
        )

    @execution_timer("Dispersion")
    def simulate(
        self,
        particles,
        duration,
        dt=None,
        start_time_index=0,
        start_elapsed_seconds=None
    ):

        if not particles:
            raise ValueError(
                "Particles tidak boleh kosong."
            )


        total_particles = len(particles)

        workers = self._worker_count(
            total_particles
        )

        execution_info(
            "[MODE] Particles : %d | Workers : %d",
            total_particles,
            workers
        )


        seed = int(
            os.environ.get(
                "VOLCANIC_MASTER_SEED",
                str(MASTER_SEED)
            )
        )

        if seed < 0:
            raise ValueError(
                "Master seed must be non-negative"
            )

        arguments = {
            "duration": duration,
            "dt": dt,
            "start_time_index": start_time_index,
            "start_elapsed_seconds": start_elapsed_seconds
        }


        if workers == 1:

            result = self._simulate_serial_candidate(
                particles,
                arguments,
                seed
            )


            return result

        chunk_size = max(
            1,
            math.ceil(
                total_particles
                / (workers * CHUNKS_PER_WORKER)
            )
        )

        def payloads():

            for start in range(
                0,
                total_particles,
                chunk_size
            ):

                end = min(
                    start + chunk_size,
                    total_particles
                )

                yield (
                    [
                        (index, particles[index])
                        for index in range(start, end)
                    ],
                    arguments,
                    seed
                )

        config = self._worker_config()

        trajectories = []
        metadata = None



        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(config,)
        ) as executor:

            batches = executor.map(
                simulate_chunk,
                payloads(),
                chunksize=1,
                buffersize=workers * 2
            )

            for batch in batches:


                if metadata is None:
                    metadata = batch["metadata"]

                trajectories.extend(
                    batch["trajectories"]
                )

        if len(trajectories) != total_particles:
            raise RuntimeError(
                "Particle count mismatch after multiprocessing"
            )



        return {
            **metadata,
            "particle_count": len(trajectories),
            "total_particles": len(trajectories),
            "trajectories": trajectories
        }
