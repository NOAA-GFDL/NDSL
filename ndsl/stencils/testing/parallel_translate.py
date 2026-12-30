import copy
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
from f90nml import Namelist

from ndsl.comm.communicator import Communicator
from ndsl.constants import HORIZONTAL_DIMS, I_DIMS, J_DIMS, N_HALO_DEFAULT
from ndsl.dsl import gt4py_utils as utils
from ndsl.dsl.stencil import StencilFactory
from ndsl.quantity import Quantity
from ndsl.stencils.testing.translate import (
    TranslateFortranData2Py,
    read_serialized_data,
)
from ndsl.utils import grid_params_from_f90nml


class ParallelTranslate:
    max_error = TranslateFortranData2Py.max_error
    near_zero = TranslateFortranData2Py.near_zero
    mmr_absolute_eps = TranslateFortranData2Py.mmr_absolute_eps
    mmr_relative_fraction = TranslateFortranData2Py.mmr_relative_fraction
    mmr_ulp = TranslateFortranData2Py.mmr_ulp
    compute_grid_option = False
    tests_grid = False
    inputs: dict[str, Any] = {}
    outputs: dict[str, Any] = {}

    def __init__(
        self,
        rank_grids: Any,
        namelist: Namelist,
        stencil_factory: StencilFactory,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if len(args) > 0:
            raise TypeError(
                "received {} positional arguments, expected 0".format(len(args))
            )
        if len(kwargs) > 0:
            raise TypeError(
                "received {} keyword arguments, expected 0".format(len(kwargs))
            )
        if not hasattr(rank_grids, "__getitem__"):
            rank_grid = rank_grids
        else:
            rank_grid = rank_grids[0]
        self.grid = rank_grid
        self._base = TranslateFortranData2Py(rank_grid, stencil_factory)
        self._base.in_vars = {
            "data_vars": {
                name: {}
                for name, data in self.inputs.items()
                if len(data.get("dims", [])) > 0
            },
            "parameters": [
                name
                for name, data in self.inputs.items()
                if len(data.get("dims", [])) == 0
            ],
        }
        self._base.out_vars = {name: {} for name in self.outputs}
        self.max_error = self._base.max_error
        self._rank_grids = rank_grids
        self.ignore_near_zero_errors: dict = {}
        self.namelist = namelist
        self.skip_test = False

    def state_list_from_inputs_list(self, inputs_list: list[dict]) -> list:
        state_list = []
        for inputs in inputs_list:
            state_list.append(self.state_from_inputs(inputs))
        return state_list

    def state_from_inputs(self, inputs: dict) -> Any:
        state = copy.copy(inputs)
        self._base.make_storage_data_input_vars(state)
        for name, properties in self.inputs.items():
            if "name" not in properties:
                properties["name"] = name
            input_data = state[name]
            if len(properties["dims"]) > 0:
                dims = properties["dims"]
                backend = self._base.stencil_factory.backend
                state[properties["name"]] = Quantity(
                    input_data,
                    dims,
                    properties["units"],
                    origin=self.grid.sizer.get_origin(dims),
                    extent=self.grid.sizer.get_extent(dims),
                    backend=backend,
                    allow_mismatch_float_precision=True,
                )
            else:
                state[properties["name"]] = input_data
        return state

    def outputs_list_from_state_list(self, state_list: list) -> list:
        outputs_list = []
        for state in state_list:
            outputs_list.append(self.outputs_from_state(state))
        return outputs_list

    def collect_input_data(self, serializer, savepoint):  # type: ignore
        input_data = {}
        for varname in self.inputs.keys():
            input_data[varname] = read_serialized_data(serializer, savepoint, varname)
        return input_data

    def outputs_from_state(self, state: Any) -> dict:
        return_dict = {}

        for name, properties in self.outputs.items():
            standard_name = properties["name"]
            if name in self._base.in_vars["data_vars"].keys():
                if "kaxis" in self._base.in_vars["data_vars"][name].keys():
                    kaxis = int(self._base.in_vars["data_vars"][name]["kaxis"])
                    dims = list(state[standard_name].dims)
                    dims.insert(kaxis, dims.pop(-1))
                    state[standard_name] = state[standard_name].transpose(dims)
            if len(properties["dims"]) > 0:
                output_slice = _serialize_slice(
                    state[standard_name],
                    properties.get("n_halo", N_HALO_DEFAULT),
                )
                return_dict[name] = utils.asarray(state[standard_name][output_slice])
            else:
                return_dict[name] = state[standard_name]
        return return_dict

    @property
    def rank_grids(self) -> Any:
        return self._rank_grids

    @property
    def layout(self) -> tuple[int, int]:
        grid_params = grid_params_from_f90nml(self.namelist)
        return grid_params["layout"]

    def compute_sequential(
        self, inputs_list: list, communicator_list: list[Communicator]
    ) -> Any:
        """Compute the outputs while iterating over a set of communicator
        objects sequentially."""
        raise NotImplementedError()

    def compute_parallel(self, inputs: dict, communicator: Communicator) -> Any:
        """Compute the outputs using one communicator operating in parallel."""
        self.compute_sequential([inputs], [communicator])


class ParallelTranslateBaseSlicing(ParallelTranslate):
    def outputs_from_state(self, state: Any) -> dict:
        if len(self.outputs) == 0:
            return {}
        outputs = {}
        storages = {}
        for name, properties in self.outputs.items():
            standard_name = properties.get("name", name)
            if isinstance(state[standard_name], Quantity):
                storages[name] = state[standard_name][:]
            elif len(self.outputs[name]["dims"]) > 0:
                storages[name] = state[standard_name]  # assume it's a storage
            else:
                outputs[name] = state[standard_name]  # scalar
        outputs.update(self._base.slice_output(storages))
        return outputs


def _serialize_slice(
    quantity: Quantity,
    n_halo: int | Sequence[int],
    real_dims: tuple[str, ...] | None = None,
) -> tuple[int | slice, ...]:
    if real_dims is None:
        real_dims = quantity.dims
    slice_list: list[int | slice] = []
    for dim, origin, extent in zip(quantity.dims, quantity.origin, quantity.extent):
        if dim in real_dims:
            if dim in HORIZONTAL_DIMS:
                if isinstance(n_halo, int):
                    halo = n_halo
                elif dim in I_DIMS:
                    halo = n_halo[0]
                elif dim in J_DIMS:
                    halo = n_halo[1]
                else:
                    raise RuntimeError(n_halo)
            else:
                halo = 0
            slice_list.append(slice(origin - halo, origin + extent + halo))
        else:
            slice_list.append(-1)
    return tuple(slice_list)


class ParallelTranslateGrid(ParallelTranslate):
    """
    Translation class which only uses quantity factory for initialization, to
    support some non-standard array dimension layouts not supported by the
    TranslateFortranData2Py initializers.
    """

    tests_grid = True

    def state_from_inputs(self, inputs: dict) -> Any:
        state = {}
        for name, properties in self.inputs.items():
            standard_name = properties.get("name", name)
            if len(properties["dims"]) > 0:
                state[standard_name] = self.grid.quantity_factory.zeros(
                    properties["dims"], properties["units"], dtype=inputs[name].dtype
                )
                input_slice = _serialize_slice(
                    state[standard_name],
                    properties.get("n_halo", N_HALO_DEFAULT),
                )
                if len(properties["dims"]) > 0:
                    state[standard_name][input_slice] = utils.asarray(
                        inputs[name], to_type=type(state[standard_name][:])
                    )
                else:
                    state[standard_name][:] = inputs[name]
                if name in self._base.in_vars["data_vars"].keys():
                    if "kaxis" in self._base.in_vars["data_vars"][name].keys():
                        kaxis = int(self._base.in_vars["data_vars"][name]["kaxis"])
                        dims = list(state[standard_name].dims)
                        k_dim = dims.pop(kaxis)
                        dims.insert(len(dims), k_dim)
                        state[standard_name] = state[standard_name].transpose(dims)
            else:
                state[standard_name] = inputs[name]
        return state

    def compute_sequential(self, *args, **kwargs):  # type: ignore
        pytest.skip(
            f"{self.__class__} only has a mpirun implementation, "
            "not running in mock-parallel"
        )


class ParallelTranslate2Py(ParallelTranslate):
    def collect_input_data(self, serializer, savepoint):  # type: ignore
        input_data = super().collect_input_data(serializer, savepoint)
        input_data.update(self._base.collect_input_data(serializer, savepoint))
        return input_data

    def compute_parallel(self, inputs: dict, communicator: Communicator) -> dict:
        inputs = {**inputs}
        inputs = self.state_from_inputs(inputs)
        inputs["comm"] = communicator
        result = self._base.compute_from_storage(inputs)
        quantity_result = self.outputs_from_state(result)
        result.update(quantity_result)
        for name, data in result.items():
            if isinstance(data, Quantity):
                result[name] = data[:]
        result.update(self._base.slice_output(result))
        return result

    def compute_sequential(self, a, b):  # type: ignore
        pytest.skip(
            f"{self.__class__} only has a mpirun implementation, "
            "not running in mock-parallel"
        )


class ParallelTranslate2PyState(ParallelTranslate2Py):
    def compute_parallel(self, inputs: dict, communicator: Communicator) -> dict:
        self._base.make_storage_data_input_vars(inputs)
        for name, properties in self.inputs.items():
            self.grid.quantity_dict_update(
                inputs, name, dims=properties["dims"], units=properties["units"]
            )
        statevars = SimpleNamespace(**inputs)
        state = {"state": statevars}
        self._base.compute_func(**state)
        return self._base.slice_output(vars(state["state"]))
