from __future__ import annotations

import enum
import os
import platform
from pathlib import Path
from typing import Any, Self

import dace.config

from ndsl import LocalComm, ndsl_log
from ndsl.backend import Backend
from ndsl.comm import Comm
from ndsl.comm.communicator import Communicator
from ndsl.comm.partitioner import Partitioner
from ndsl.dsl import NDSL_COMPILER_SILENCE, NDSL_GLOBAL_PRECISION
from ndsl.dsl.caches import (
    FV3CodePath,
    get_cache_directory,
    get_cache_fullpath,
    identify_code_path,
)
from ndsl.dsl.dace.hardware_config import get_gpu_hardware_defaults
from ndsl.optional_imports import cupy as cp
from ndsl.performance.collector import (
    AbstractPerformanceCollector,
    NullPerformanceCollector,
    PerformanceCollector,
)

from gt4py.cartesian import config as gt_config
from gt4py.cartesian.config import GT4PY_COMPILE_OPT_LEVEL
from gt4py.cartesian.utils.compiler import (
    CxxCompilerName,
    cxx_compiler_defaults,
    gpu_configuration,
)

# This can be turned on to revert compilation for orchestration
# in a rank-compile-itself more, instead of the distributed top-tile
# mechanism.
DEACTIVATE_DISTRIBUTED_DACE_COMPILE = False


def _sync_gpu_option() -> bool:
    """
    Force synchronize after each kernel call.

    Debugging Dace orchestration deeper can be done by turning on `syncdebug`.
    We control this Dace configuration below with our own override.
    """
    return os.getenv("NDSL_DACE_FORCE_SYNC_GPU", "False").lower() == "true"


def _is_corner(rank: int, partitioner: Partitioner) -> bool:
    if partitioner.tile.on_tile_bottom(rank):
        if partitioner.tile.on_tile_left(rank):
            return True
        if partitioner.tile.on_tile_right(rank):
            return True
    if partitioner.tile.on_tile_top(rank):
        if partitioner.tile.on_tile_left(rank):
            return True
        if partitioner.tile.on_tile_right(rank):
            return True
    return False


def _smallest_rank_bottom(x: int, y: int, layout: tuple[int, int]) -> bool:
    return y == 0 and x == 1


def _smallest_rank_top(x: int, y: int, layout: tuple[int, int]) -> bool:
    return y == layout[1] - 1 and x == 1


def _smallest_rank_left(x: int, y: int, layout: tuple[int, int]) -> bool:
    return x == 0 and y == 1


def _smallest_rank_right(x: int, y: int, layout: tuple[int, int]) -> bool:
    return x == layout[0] - 1 and y == 1


def _smallest_rank_middle(x: int, y: int, layout: tuple[int, int]) -> bool:
    return layout[0] > 1 and layout[1] > 1 and x == 1 and y == 1


def _determine_compiling_ranks(
    config: DaceConfig,
    partitioner: Partitioner,
) -> bool:
    """
    We try to map every layout to a 3x3 layout which MPI ranks
    looks like
        6 7 8
        3 4 5
        0 1 2
    Using the partitioner we find mapping of the given layout
    to all of those. For example on 4x4 layout
        12 13 14 15
        8  9  10 11
        4  5  6  7
        0  1  2  3
    therefore we map
        0 -> 0
        1 -> 1
        2 -> NOT COMPILING
        3 -> 2
        4 -> 3
        5 -> 4
        6 -> NOT COMPILING
        7 -> 5
        8 -> NOT COMPILING
        9 -> NOT COMPILING
        10 -> NOT COMPILING
        11 -> NOT COMPILING
        12 -> 6
        13 -> 7
        14 -> NOT COMPILING
        15 -> 8
    """

    if config._single_code_path:
        return config.my_rank == 0

    # Tile 0 compiles
    if partitioner.tile_index(config.my_rank) != 0:
        return False

    # Corners compile
    if _is_corner(config.my_rank, partitioner):
        return True

    y, x = partitioner.tile.subtile_index(config.my_rank)

    # If edge or center tile, we give way to the smallest rank
    return (
        _smallest_rank_left(x, y, config.layout)
        or _smallest_rank_bottom(x, y, config.layout)
        or _smallest_rank_middle(x, y, config.layout)
        or _smallest_rank_right(x, y, config.layout)
        or _smallest_rank_top(x, y, config.layout)
    )


class DaCeOrchestration(enum.Enum):
    """
    Orchestration mode for DaCe

        BuildAndRun: compile & save SDFG, then run
        Build: compile & save SDFG only
        Run: load from .so and run, will fail if .so is not available
    """

    BuildAndRun = 0
    Build = 1
    Run = 2


class DaceConfig:
    def __init__(
        self,
        communicator: Communicator | None,
        backend: Backend,
        tile_nx: int = 0,
        tile_nz: int = 0,
        orchestration: DaCeOrchestration | None = None,
        time: bool = False,
        single_code_path: bool = False,
    ):
        """Specialize the DaCe configuration for NDSL use.

        Dev note: This class wrongly carries two runtime values:
            - `loaded_dace_executables`: cache of loaded SDFG & cached arguments
            - `performance_collector`: runtime timer shared for all runtime call
                of orchestrate code

        Args:
            communicator: used for setting the distributed caches
            backend: string for the backend
            tile_nx: x/y domain size for a single tile
            tile_nz: z domain size for a single tile
            orchestration: orchestration mode from DaCeOrchestration
            time: trigger performance collection, available to user with
                `performance_collector`
            single_code_path: code is expected to be the same on every rank (case
                of column-physics) and therefore can be compiled once
        """

        self._backend = backend
        self._single_code_path = single_code_path
        # Recording SDFG loaded for fast re-access
        # ToDo: DaceConfig becomes a bit more than a read-only config
        #       with this. Should be refactored into a DaceExecutor carrying a config
        if not time:
            self.performance_collector: AbstractPerformanceCollector = (
                NullPerformanceCollector()
            )
        else:
            self.set_timer(communicator.comm if communicator else None)

        # Temporary. This is a bit too out of the ordinary for the common user.
        # We should refactor the architecture to allow for a `gtc:orchestrated:dace:X`
        # backend that would signify both the `CPU|GPU` split and the orchestration mode
        if orchestration is None:
            fv3_dacemode_env_var = os.getenv("FV3_DACEMODE", "BuildAndRun")
            # The below condition guards against defining empty FV3_DACEMODE and
            # awkward behavior of os.getenv returning "" even when not defined
            if fv3_dacemode_env_var is None or fv3_dacemode_env_var == "":
                fv3_dacemode_env_var = "BuildAndRun"
            self._orchestrate = DaCeOrchestration[fv3_dacemode_env_var]
        else:
            self._orchestrate = orchestration

        # Verbose optimizations
        self.verbose_orchestration = (
            os.getenv("NDSL_VERBOSE_ORCHESTRATION", "False").lower() == "true"
        )
        self.verbose_schedule_tree_optimizations = (
            os.getenv("NDSL_VERBOSE_SCHEDULE_TREE_OPTIMIZATIONS", "False").lower()
            == "true"
        )

        # We hijack the optimization level of GT4Py because we don't
        # have the configuration at NDSL level, but we do use the GT4Py
        # level
        # TODO: if GT4PY opt level is funneled via NDSL - use it here
        optimization_level = int(GT4PY_COMPILE_OPT_LEVEL)

        # Set the configuration of DaCe to a rigid & tested set of divergence
        # from the defaults when orchestrating
        if self.is_dace_orchestrated():
            # NDSL has its own rank-aware system
            dace.config.Config.set("cache_distaware", value=False)

            compiler_build_type = "Release"
            if optimization_level == 0:
                compiler_build_type = "Debug"
            elif optimization_level == 2 or optimization_level == 1:
                compiler_build_type = "RelWithDebInfo"
            dace.config.Config.set(
                "compiler",
                "build_type",
                value=compiler_build_type,
            )
            dace.config.Config.set(
                "compiler",
                "cpp_standard",
                value="20",
            )

            # Detecting neoverse-v1/2 requires an external package, we swap it
            # for a read on GH200 nodes themselves.
            is_arm_neoverse = (
                cp is not None
                and cp.cuda.runtime.getDeviceProperties(0)["name"]
                == b"NVIDIA GH200 480GB"
            )
            cxx_defaults = cxx_compiler_defaults(GT4PY_COMPILE_OPT_LEVEL)

            # Resolve "march/mtune" option for GPU
            # - turn on numeric-centric SSE by (avx2)
            # - Neoverse-V2 Grace CPU is too new for GCC 14 and -march=native will fail
            # - use alternative march=armv8-a instead
            # - use `-march=native` on APPLE_CLANG (assume arm-based M-chips)
            march_cpu = (
                "armv8-a"
                if is_arm_neoverse
                else ("native" if platform.system() == "Darwin" else "core-avx2")
            )
            # To insure IEEE 754 floating point compliance we forbid any use of
            # the Fuse Multiple Add instructions
            no_fma_instructions = "-ffp-contract=off"
            if cxx_defaults.name == CxxCompilerName.GNU:
                if int(GT4PY_COMPILE_OPT_LEVEL) > 1:
                    optimization_flags = (
                        f"{no_fma_instructions} "
                        "-funroll-loops "
                        "-ffinite-loops "
                        "-fno-math-errno "
                        "-fno-trapping-math "
                        "-fprefetch-loop-arrays "
                        "-fno-semantic-interposition "
                    )
                else:
                    optimization_flags = f"{no_fma_instructions}"
            elif cxx_defaults.name == CxxCompilerName.CLANG:
                optimization_flags = (
                    "-fPIC "
                    f"{no_fma_instructions} "
                    "-faligned-new "
                    "-Wno-unused-label "
                    "-Wno-unused-parameter "
                )
            elif cxx_defaults.name == CxxCompilerName.INTEL:
                optimization_flags = f"{no_fma_instructions} "
            else:
                optimization_flags = f"{no_fma_instructions} "
            cpp_standard = "c++20"
            warnings_policy = "-w" if NDSL_COMPILER_SILENCE else "-Wall"
            dace.config.Config.set(
                "compiler",
                "cpu",
                "args",
                value=(
                    f"-march={march_cpu} {optimization_flags} "
                    f" {warnings_policy} {cxx_defaults.cxx_compile_flags} "
                    f" -std={cpp_standard}"
                ),
            )
            # Potentially buggy - deactivate
            dace.config.Config.set(
                "compiler",
                "cpu",
                "openmp_sections",
                value=0,
            )

            # Dev NOTE: the DaCe CI doesn't pull from our `pinned` version of DaCe so we have
            #           to try/except up until those options are merged into mainline
            try:
                dace.config.Config.set(
                    "compiler",
                    "outlining",
                    "enabled",
                    value=False,  # TODO: outline works locally but dies on the HPC
                )
            except KeyError:
                ndsl_log.debug("Outlining is not available")

            # Resolve "march/mtune" option for GPU
            # - turn on numeric-centric SSE by default
            # - Neoverse-V2 Grace CPU will fail
            # - use alternative mcpu=native instead
            march_option = "-mcpu=native" if is_arm_neoverse else "-march=native"
            # Removed --fast-math
            gpu_config = gpu_configuration(GT4PY_COMPILE_OPT_LEVEL)
            gpu_cflags = " ".join(gpu_config.gpu_compile_flags).strip()
            dace.config.Config.set(
                "compiler",
                "cuda",
                "args",
                value=f"{warnings_policy} -Xcompiler {march_option} {gpu_cflags}",
            )
            # Target compilation for hardware micro-code capacities
            gpu_defaults = get_gpu_hardware_defaults()
            dace.config.Config.set(
                "compiler",
                "cuda",
                "cuda_arch",
                value=f"{gpu_defaults.compute_capability}",
            )
            # Fix the `host` compiler for NVCC to not use Intel (since it will crash) - hopefully
            # some form of GCC is around...
            if backend.is_gpu_backend() and cxx_defaults.name == CxxCompilerName.INTEL:
                dace.config.Config.set("compiler", "cpu", "executable", value="g++")

            # Default block size for kernels launch
            dace.config.Config.set(
                "compiler",
                "cuda",
                "default_block_size",
                value=str(gpu_defaults.block_size)[1:-1],
            )
            # Potentially buggy - deactivate
            dace.config.Config.set(
                "compiler",
                "cuda",
                "max_concurrent_streams",
                value=-1,  # no concurrent streams, every kernel on defaultStream
            )
            # Speed up built time
            dace.config.Config.set(
                "compiler",
                "cuda",
                "unique_functions",
                value="none",
            )
            # Enable to debug GPU failures
            dace.config.Config.set(
                "compiler",
                "cuda",
                "syncdebug",
                value=_sync_gpu_option(),
            )
            # Required to True for gt4py storage/memory
            dace.config.Config.set(
                "compiler",
                "allow_view_arguments",
                value=True,
            )
            # Debug lineinfo is incorrect anyway for the stencils
            dace.config.Config.set(
                "compiler",
                "lineinfo",
                value="none",
            )
            if NDSL_GLOBAL_PRECISION == 32:
                # When using 32-bit float, we flip the default dtypes to be all
                # C, e.g. 32 bit.
                dace.Config.set(
                    "compiler",
                    "default_data_types",
                    value="c",
                )

            # Caching the compile command is not multi-process safe and will lead
            # to concurrent compile saving the .so in the same folder
            dace.Config.set("compiler", "command_cache", value=False)

            # Required for HaloEx callbacks and general code sanity
            dace.config.Config.set(
                "frontend",
                "dont_fuse_callbacks",
                value=True,
            )
            # Unroll no loop.
            # Dev NOTE: while unrolling small loop could have an impact on speed
            #           especially small loop, the cost of potential increase in
            #           build time is too high. The user needs to use `nounroll`
            #           on it's own code, shifting an optimization responsibility
            #           away from the DSL. We opt for the default - no unrolling.
            dace.config.Config.set(
                "frontend",
                "unroll_threshold",
                value=-1,
            )
            # Allow for a longer stack dump when parsing fails
            dace.config.Config.set(
                "frontend",
                "verbose_errors",
                value=True,
            )
            # Build speed up by removing some deep copies
            dace.config.Config.set(
                "store_history",
                value=False,
            )

        # Attempt to kill the dace.conf to avoid confusion
        dace_conf_to_kill = dace.config.Config.cfg_filename()
        if dace_conf_to_kill is not None:
            Path(dace_conf_to_kill).unlink(missing_ok=True)

        self.tile_resolution = [tile_nx, tile_nx, tile_nz]

        # Distributed build required info
        if communicator:
            self.my_rank = communicator.rank
            self.rank_size = communicator.comm.Get_size()
            self.code_path = identify_code_path(
                self.my_rank,
                communicator.partitioner,
                single_code_path=self._single_code_path,
            )
            self.layout = communicator.partitioner.layout
            self._do_compile = (
                DEACTIVATE_DISTRIBUTED_DACE_COMPILE
                or _determine_compiling_ranks(self, communicator.partitioner)
            ) and self._orchestrate != DaCeOrchestration.Run
        else:
            self.my_rank = 0
            self.rank_size = 1
            self.code_path = FV3CodePath.All
            self.layout = (1, 1)
            self._do_compile = self._orchestrate != DaCeOrchestration.Run

        self._set_distributed_caches()

    def is_dace_orchestrated(self) -> bool:
        return self._backend.is_orchestrated()

    def is_gpu_backend(self) -> bool:
        return self._backend.is_gpu_backend()

    def get_backend(self) -> Backend:
        return self._backend

    def get_orchestrate(self) -> DaCeOrchestration:
        return self._orchestrate

    def is_compiling(self) -> bool:
        return self._do_compile

    @property
    def do_compile(self) -> bool:
        """Backward API compatibility"""
        return self.is_compiling()

    def get_sync_debug(self) -> bool:
        return dace.config.Config.get_bool("compiler", "cuda", "syncdebug")

    def as_dict(self) -> dict[str, Any]:
        return {
            "_orchestrate": str(self._orchestrate.name),
            "_backend": self._backend.as_humanly_readable(),
            "my_rank": self.my_rank,
            "rank_size": self.rank_size,
            "layout": self.layout,
            "tile_resolution": self.tile_resolution,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        config = cls(
            None,
            backend=Backend(data["_backend"]),
            orchestration=DaCeOrchestration[data["_orchestrate"]],
        )
        config.my_rank = data["my_rank"]
        config.rank_size = data["rank_size"]
        config.layout = data["layout"]
        config.tile_resolution = data["tile_resolution"]
        # TODO
        # Computed properties like `self.code_path` and `self.do_compile`
        # aren't updated.
        # We also don't `set_distributed_caches()` based on that updated
        # information.
        raise NotImplementedError(
            "Implementation of `DaceConfig.from_dict()` is incomplete."
        )

    def set_timer(self, comm: Comm | None) -> None:
        """Set timer on configuration externally"""
        # TODO: this absolutely should not be a on a Configuration object
        #      and even less setup outside. Madness, we have lost our ways...
        self.performance_collector = PerformanceCollector(
            "InternalOrchestrationTimer",
            comm=(LocalComm(0, 6, {}) if comm is None else comm),
        )

    def _set_distributed_caches(self, force_build: bool = False) -> None:
        """In Run mode, check required file then point current rank cache to source cache.

        Optional: force build irregardless of backend or orchestration mode.
        """

        # Execute specific initialization per orchestration state
        if not self.get_backend().is_orchestrated() and not force_build:
            return

        # Check that we have all the file we need to early out in case
        # of issues.
        orchestration_mode = self.get_orchestrate()
        if orchestration_mode == DaCeOrchestration.Run and not force_build:
            import os

            cache_directory = get_cache_fullpath(self.code_path)
            if not os.path.exists(cache_directory):
                raise RuntimeError(
                    f"{orchestration_mode} error: Could not find caches for rank "
                    f"{self.my_rank} at {cache_directory}"
                )

        # Set read/write caches to the target rank
        if self._do_compile:
            verb = "reading/writing"
        else:
            verb = "reading"

        gt_config.cache_settings["dir_name"] = get_cache_directory(self.code_path)

        # NOTE: In the (rare) case we orchestrate code _without_ any stencils, we need
        # to set the build folder. The other code is in FrozenStencil and deals with the
        # case of `dace` used in both orchestrated and not orchestrated.
        # A better build system would deal with this in BOTH cases.
        dace.config.Config.set(
            "default_build_folder",
            value="{gt_root}/{gt_cache}/dacecache".format(
                gt_root=gt_config.cache_settings["root_path"],
                gt_cache=gt_config.cache_settings["dir_name"],
            ),
        )

        ndsl_log.info(
            f"[{orchestration_mode}] Rank {self.my_rank} "
            f"{verb} cache {gt_config.cache_settings['dir_name']}"
        )
