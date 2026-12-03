module diffstruc__global
  !! Library-wide parameter constants.
  !!
  !! This module holds *parameters only*. All mutable state -- registries,
  !! pools, counters, phase tags, recursion limits and thread settings --
  !! lives in a context (see `array_context_type`), so a thread that owns a
  !! context touches no shared variable.
  implicit none

  integer, parameter :: diffstruc__init_map_cap = 64
  !! Initial capacity of pointer maps used when copying graphs

  integer, parameter :: diffstruc__default_max_recursion_depth = 1000
  !! Default recursion depth limit for graph traversals; a context may lower
  !! or raise its own copy

  integer, parameter :: diffstruc__parallel_min_elems = 262144
  !! Minimum number of elements (elements x samples) before a kernel asks for
  !! an OpenMP team. Below this a parallel region costs more than it saves.
  !! Stage 2 measured 131072 against 262144; 131072 showed no gain (the
  !! smallest sweep case, 256x256, is still below both) so the larger
  !! break-even point is kept.

  integer, parameter :: diffstruc__parallel_elems_per_thread = 131072
  !! Work (elements x samples) each thread should carry. The team size is
  !! `work / this` clamped to the available threads, so a small node stays
  !! serial and a large one scales with its size. 262144 capped the
  !! 1024x1024 case at four threads; 131072 lets it request eight. Stage 2
  !! measured 131072 against 65536 at 1/2/4/8 threads: 131072 was at least
  !! as fast for chain A/B at 1024x1024 and 2048x2048, within run-to-run
  !! noise, so the larger threshold is kept.

end module diffstruc__global
