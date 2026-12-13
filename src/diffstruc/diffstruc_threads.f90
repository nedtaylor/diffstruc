module diffstruc__threads
  !! Optional OpenMP support and per-context thread policy.
  !!
  !! The library builds and runs without OpenMP: every `!$omp` directive is a
  !! comment and every team size is 1. Compiled with `-fopenmp`, a kernel asks
  !! for a team only when its work exceeds `diffstruc__parallel_min_elems`.
  !!
  !! No mutable state lives here. The requested thread count and the runtime
  !! default are captured per context when it is created, so threads using
  !! different contexts never affect each other. `team_size` is pure, which
  !! lets the reverse-mode partial kernels (whose interfaces are `pure`) use
  !! it.
  use, intrinsic :: iso_fortran_env, only: int64
  use diffstruc__global, only: diffstruc__parallel_min_elems, &
       diffstruc__parallel_elems_per_thread
  use diffstruc__types, only: array_type, array_context_type, context_of
#ifdef _OPENMP
  use omp_lib, only: omp_get_max_threads, omp_in_parallel
#endif
  implicit none
  private

  public :: team_size, available_threads, in_parallel
  public :: set_num_threads, get_num_threads
  public :: team_size_for, kernel_team, effective_threads

contains


!###############################################################################
  pure integer function team_size(n_elem, n_samples, n_requested, &
       n_available) result(nth)
    !! Threads a kernel should request (1 means run serial).
    implicit none

    ! Arguments
    integer, intent(in) :: n_elem
    !! Elements per sample
    integer, intent(in) :: n_samples
    !! Samples
    integer, intent(in) :: n_requested
    !! Threads requested by the context (0 = runtime default)
    integer, intent(in) :: n_available
    !! Runtime default captured by the context (>= 1)

    ! Local variables
    integer :: n
    integer(int64) :: work

    n = max(1, n_available)
    if(n_requested > 0) n = n_requested
    if(n <= 1) then
       nth = 1
       return
    end if
    work = int(max(1, n_elem), int64) * int(max(1, n_samples), int64)
    if(work < int(diffstruc__parallel_min_elems, int64)) then
       nth = 1
       return
    end if
    nth = int(max(1_int64, work / &
         int(diffstruc__parallel_elems_per_thread, int64)))
    nth = min(n, nth)
  end function team_size
!###############################################################################


!###############################################################################
  integer function available_threads()
    !! The runtime's default OpenMP team size (1 without OpenMP).
    implicit none
#ifdef _OPENMP
    available_threads = max(1, omp_get_max_threads())
#else
    available_threads = 1
#endif
  end function available_threads

  logical function in_parallel()
    !! Whether the caller is already inside an OpenMP parallel region.
#ifdef _OPENMP
    in_parallel = omp_in_parallel()
#else
    in_parallel = .false.
#endif
  end function in_parallel
!###############################################################################


!###############################################################################
  subroutine set_num_threads(ctx, n_threads)
    !! Sets the thread count used by this context's kernels.
    type(array_context_type), intent(in) :: ctx
    integer, intent(in) :: n_threads

    if(associated(ctx%state)) ctx%state%n_threads = max(0, n_threads)
  end subroutine set_num_threads
!###############################################################################


!###############################################################################
  function get_num_threads(ctx) result(n_threads)
    !! The thread count this context's kernels request (0 = OpenMP default).
    type(array_context_type), intent(in) :: ctx
    integer :: n_threads

    n_threads = 0
    if(associated(ctx%state)) n_threads = ctx%state%n_threads
  end function get_num_threads
!###############################################################################


!###############################################################################
  pure function team_size_for(this, n_elem, n_samples) result(nth)
    !! Threads a kernel on this array should request (1 = serial).
    class(array_type), intent(in) :: this
    integer, intent(in) :: n_elem, n_samples

    integer :: requested, available, nth

    requested = 0
    available = 1
    if(associated(this%ctx%state)) then
       requested = this%ctx%state%n_threads
       available = this%ctx%state%n_available
    end if
    nth = team_size(n_elem, n_samples, requested, available)
  end function team_size_for
!###############################################################################


!###############################################################################
  function kernel_team(this, n_elem, n_samples) result(nth)
    !! Threads a kernel should use, or 1 inside an existing team.
    class(array_type), intent(in) :: this
    integer, intent(in) :: n_elem, n_samples

    integer :: nth

    nth = team_size_for(this, n_elem, n_samples)
    if(nth > 1) then
       if(in_parallel()) nth = 1
    end if
  end function kernel_team
!###############################################################################


!###############################################################################
  function effective_threads(this) result(nth)
    !! Thread count for an application kernel on this array.
    !!
    !! Uses the array's context when it requested a count, otherwise the
    !! runtime maximum (1 without OpenMP).
    class(array_type), intent(in) :: this

    integer :: nth, requested

    requested = get_num_threads(context_of(this))
    if(requested > 0) then
       nth = max(1, requested)
    else
       nth = available_threads()
    end if
  end function effective_threads
!###############################################################################

end module diffstruc__threads
