import copy
import os.path
import subprocess
from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np

from ndsl import ndsl_log
from ndsl.backend import Backend
from ndsl.comm.comm_abc import Comm
from ndsl.optional_imports import cupy as cp
from ndsl.performance.report import (
    Report,
    TimeReport,
    collect_data_and_write_to_file,
    collect_keys_from_data,
    gather_hit_counts,
    get_experiment_info,
    write_to_timestamped_json,
)
from ndsl.performance.timer import NullTimer, Timer
from ndsl.utils import GPU_AVAILABLE


class AbstractPerformanceCollector(Protocol):
    total_timer: Timer
    timestep_timer: Timer

    def collect_performance(self) -> None: ...

    def clock_timestep(self, name: str) -> Any: ...

    def write_out_performance(
        self,
        backend: Backend,
        is_orchestrated: bool,
        dt_atmos: float,
    ) -> None: ...

    def write_out_rank_0(
        self, backend: Backend, is_orchestrated: bool, dt_atmos: float, sim_status: str
    ) -> None: ...

    @classmethod
    def start_cuda_profiler(cls) -> None:
        if GPU_AVAILABLE:
            cp.cuda.profiler.start()

    @classmethod
    def stop_cuda_profiler(cls) -> None:
        if GPU_AVAILABLE:
            cp.cuda.profiler.stop()

    @classmethod
    def mark_cuda_profiler(cls, message: str) -> None:
        if GPU_AVAILABLE:
            cp.cuda.nvtx.Mark(message)


class PerformanceCollector(AbstractPerformanceCollector):
    def __init__(self, experiment_name: str, comm: Comm) -> None:
        self.times_per_step: list[Mapping[str, float]] = []
        self.hits_per_step: list[Mapping[str, int]] = []
        self.timestep_timer = Timer()
        self.total_timer = Timer()
        self.experiment_name = experiment_name
        self.comm = comm

    def clear(self) -> None:
        self.times_per_step = []
        self.hits_per_step = []

    def collect_performance(self) -> None:
        """
        Take the accumulated timings and flush them into a new entry
        in times_per_step and hits_per_step.
        """
        self.times_per_step.append(self.timestep_timer.times)
        self.hits_per_step.append(self.timestep_timer.hits)
        self.timestep_timer.reset()

    def clock_timestep(self, name: str) -> Any:
        class Wrapper:
            def __init__(self, collector: PerformanceCollector, name: str) -> None:
                self.collector = collector
                self.name = name

            def __enter__(self) -> None:
                self.collector.timestep_timer.start(name)

            def __exit__(self, type, value, traceback):  # type: ignore[no-untyped-def]
                self.collector.timestep_timer.stop(name)
                self.collector.collect_performance()

        return Wrapper(self, name)

    def write_out_rank_0(
        self,
        backend: Backend,
        is_orchestrated: bool,
        dt_atmos: float,
        sim_status: str,
    ) -> None:
        if self.comm.Get_rank() == 0:
            git_hash = "None"
            while {} in self.hits_per_step:
                self.hits_per_step.remove({})
            keys = collect_keys_from_data(self.times_per_step)
            data: list[float] = []
            timing_info = {}
            for timer_name in keys:
                data.clear()
                for data_point in self.times_per_step:
                    if timer_name in data_point:
                        data.append(data_point[timer_name])
                times = copy.deepcopy(np.array(data).tolist())
                timing_info[timer_name] = TimeReport(
                    hits=0,
                    times=times,
                    mean=np.mean(times),
                    median=np.median(times),
                    std_deviation=np.std(times),
                )
            exp_info = get_experiment_info(
                self.experiment_name,
                len(self.hits_per_step) - 1,
                backend,
                git_hash,
            )
            timing_info = gather_hit_counts(self.hits_per_step, timing_info)
            report = Report(
                setup=exp_info,
                times=timing_info,
                dt_atmos=dt_atmos,
                sim_status=sim_status,
            )
            filename = write_to_timestamped_json(report, self.experiment_name)
            ndsl_log.info(f"Performance report in : {filename}")
        else:
            pass

    def write_out_performance(
        self,
        backend: Backend,
        is_orchestrated: bool,
        dt_atmos: float,
    ) -> None:
        if self.comm.Get_rank() == 0:
            try:
                driver_path = os.path.dirname(__file__)
                git_hash = (
                    subprocess.check_output(
                        ["git", "-C", driver_path, "rev-parse", "HEAD"]
                    )
                    .decode()
                    .rstrip()
                )
            except subprocess.CalledProcessError:
                git_hash = "None"
        else:
            git_hash = None
        git_hash = self.comm.bcast(git_hash, root=0)

        self.times_per_step.append(self.total_timer.times)
        self.hits_per_step.append(self.total_timer.hits)
        self.comm.Barrier()
        while {} in self.hits_per_step:
            self.hits_per_step.remove({})
        collect_data_and_write_to_file(
            len(self.hits_per_step) - 1,
            backend,
            is_orchestrated,
            git_hash,  # type: ignore[arg-type]
            self.comm,
            self.hits_per_step,
            self.times_per_step,
            self.experiment_name,
            dt_atmos,
        )


class NullPerformanceCollector(AbstractPerformanceCollector):
    def __init__(self) -> None:
        self.total_timer = NullTimer()
        self.timestep_timer = NullTimer()

    def collect_performance(self) -> None:
        pass

    def write_out_performance(
        self,
        backend: Backend,
        is_orchestrated: bool,
        dt_atmos: float,
    ) -> None:
        pass

    def write_out_rank_0(
        self, backend: Backend, is_orchestrated: bool, dt_atmos: float, sim_status: str
    ) -> None:
        pass

    def clock_timestep(self, name: str) -> Any:
        pass
