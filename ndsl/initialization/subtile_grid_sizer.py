import numbers
from collections.abc import Iterable
from typing import Self

import ndsl.constants as constants
from ndsl.backend import Backend
from ndsl.comm.partitioner import TilePartitioner
from ndsl.constants import N_HALO_DEFAULT
from ndsl.initialization.grid_sizer import DataDimensions, GridSizer


class SubtileGridSizer(GridSizer):
    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        n_halo: int,
        data_dimensions: DataDimensions,
        backend: Backend,
        *,
        pad_non_interface_dimensions: bool = False,
    ) -> None:
        for name, size in data_dimensions.items():
            if not isinstance(size, numbers.Integral):
                raise TypeError(
                    f"Wrong size type for data dimension '{name}'. Expected an integral number type, got {type(size)}."
                )

        super().__init__(nx, ny, nz, n_halo, data_dimensions)

        fortran_style_memory = backend.is_fortran_aligned()

        # TODO: pad_non_interface_dimensions should not be kept. In general
        #       this should _always_ be False and non-interface dimensions never padded by default
        self._pad_non_interface_dimensions = (
            not fortran_style_memory or pad_non_interface_dimensions
        )

    @classmethod
    def from_tile_params(
        cls,
        nx_tile: int,
        ny_tile: int,
        nz: int,
        n_halo: int,
        layout: tuple[int, int],
        *,
        backend: Backend,
        data_dimensions: DataDimensions | None = None,
        tile_partitioner: TilePartitioner | None = None,
        tile_rank: int = 0,
        pad_non_interface_dimensions: bool = False,
    ) -> Self:
        """Create a SubtileGridSizer from parameters about the full tile.

        Args:
            nx_tile: number of x cell centers on the tile
            ny_tile: number of y cell centers on the tile
            nz: number of vertical levels
            n_halo: number of halo points
            layout: (y, x) number of ranks along tile edges
            backend: current backend in use
            data_dimensions: lengths of any non-x/y/z dimensions,
                such as land or radiation dimensions
            tile_partitioner (optional): partitioner object for the tile. By default, a
                TilePartitioner is created with the given layout
            tile_rank (optional): rank of this subtile
        """
        if data_dimensions is None:
            data_dimensions = {}

        if tile_partitioner is None:
            tile_partitioner = TilePartitioner(layout)
        y_slice, x_slice = tile_partitioner.subtile_slice(
            tile_rank,
            [constants.J_DIM, constants.I_DIM],
            [ny_tile, nx_tile],
            overlap=True,
        )
        nx = x_slice.stop - x_slice.start
        ny = y_slice.stop - y_slice.start

        # TODO: Remove after vector halo update issue resolved
        if nx <= n_halo:
            raise Exception(
                "SubtileGridSizer::from_tile_params: Compute domain extent must be greater than halo size"
            )
        if ny <= n_halo:
            raise Exception(
                "SubtileGridSizer::from_tile_params: Compute domain extent must be greater than halo size"
            )

        return cls(
            nx,
            ny,
            nz,
            n_halo,
            data_dimensions,
            backend,
            pad_non_interface_dimensions=pad_non_interface_dimensions,
        )

    @classmethod
    def from_namelist(
        cls,
        namelist: dict,
        tile_partitioner: TilePartitioner | None = None,
        tile_rank: int = 0,
        *,
        backend: Backend,
    ) -> Self:
        """Create a SubtileGridSizer from a Fortran namelist.

        Args:
            namelist: A namelist for the fv3gfs fortran model
            tile_partitioner (optional): a partitioner to use for segmenting the tile.
                By default, a TilePartitioner is used
            tile_rank (optional): current rank on tile. Default is 0. Only matters if
                different ranks have different domain shapes. If tile_partitioner
                is a TilePartitioner, this argument does not matter
            backend: current backend in use
        """
        if "fv_core_nml" in namelist.keys():
            layout = namelist["fv_core_nml"]["layout"]
            # npx and npy in the namelist are cell centers, but npz is mid levels
            nx_tile = namelist["fv_core_nml"]["npx"] - 1
            ny_tile = namelist["fv_core_nml"]["npy"] - 1
            nz = namelist["fv_core_nml"]["npz"]
        elif "nx_tile" in namelist.keys():
            layout = namelist["layout"]
            # everything is cell centered in this format
            nx_tile = namelist["nx_tile"]
            ny_tile = namelist["nx_tile"]
            nz = namelist["nz"]
        else:
            raise KeyError(
                "Namelist format is unrecognized, "
                "expected to find nx_tile or fv_core_nml"
            )
        return cls.from_tile_params(
            nx_tile=nx_tile,
            ny_tile=ny_tile,
            nz=nz,
            n_halo=N_HALO_DEFAULT,
            layout=layout,
            tile_partitioner=tile_partitioner,
            tile_rank=tile_rank,
            backend=backend,
        )

    @property
    def dim_extents(self) -> dict[str, int]:
        return_dict = {key: int(value) for key, value in self.data_dimensions.items()}
        return_dict.update(
            {
                constants.I_DIM: self.nx,
                constants.I_INTERFACE_DIM: self.nx + 1,
                constants.J_DIM: self.ny,
                constants.J_INTERFACE_DIM: self.ny + 1,
                constants.K_DIM: self.nz,
                constants.K_INTERFACE_DIM: self.nz + 1,
            }
        )
        return return_dict

    def get_origin(self, dims: Iterable[str]) -> tuple[int, ...]:
        return_list = [
            self.n_halo if dim in constants.HORIZONTAL_DIMS else 0 for dim in dims
        ]
        return tuple(return_list)

    def get_extent(self, dims: Iterable[str]) -> tuple[int, ...]:
        extents = self.dim_extents
        return tuple(extents[dim] for dim in dims)

    def get_shape(self, dims: Iterable[str]) -> tuple[int, ...]:
        shape_dict = {key: int(value) for key, value in self.data_dimensions.items()}
        # Check of we pad non-interface variables to have the same shape as interface variables
        pad = 1 if self._pad_non_interface_dimensions else 0
        shape_dict.update(
            {
                constants.I_DIM: self.nx + pad + 2 * self.n_halo,
                constants.I_INTERFACE_DIM: self.nx + 1 + 2 * self.n_halo,
                constants.J_DIM: self.ny + pad + 2 * self.n_halo,
                constants.J_INTERFACE_DIM: self.ny + 1 + 2 * self.n_halo,
                constants.K_DIM: self.nz + pad,
                constants.K_INTERFACE_DIM: self.nz + 1,
            }
        )
        return tuple(shape_dict[dim] for dim in dims)
