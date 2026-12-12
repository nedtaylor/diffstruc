#include "ifx_compat.h"
program test_effective_threads
  !! Checks the application-facing thread resolution of `effective_threads`.
  !!
  !! A handle bound to a context that requested a count reports that count
  !! (clamped to at least one). An unbound handle uses its default context,
  !! which requests the runtime default.
  use diffstruc
#ifdef _OPENMP
  use omp_lib, only: omp_get_max_threads
#endif
  implicit none

  type(array_type) IFX_TEST_SAVE :: a, b, c
  type(array_context_type) :: ctx
  integer :: runtime_max

  runtime_max = 1
#ifdef _OPENMP
  runtime_max = max(1, omp_get_max_threads())
#endif

  call check('default context', effective_threads(a), runtime_max)

  call new_context(ctx, n_threads=1)
  b%ctx = ctx
  call check('explicit one thread', effective_threads(b), 1)
  call destroy_context(ctx)

  call new_context(ctx, n_threads=3)
  c%ctx = ctx
  call check('explicit three threads', effective_threads(c), 3)
  call destroy_context(ctx)

#ifdef _OPENMP
  write(*, '(A,I0,A)') 'effective_threads checks passed (runtime max ', &
       runtime_max, ')'
#else
  write(*, '(A)') 'effective_threads checks passed (serial build)'
#endif

contains

  subroutine check(label, actual, expected)
    character(len=*), intent(in) :: label
    integer, intent(in) :: actual, expected

    if(actual /= expected) then
       write(0, '(A,A)') 'thread count mismatch: ', label
       write(0, '(A,I0,2(1X,I0))') 'actual/expected ', actual, expected
       stop 1
    end if
  end subroutine check

end program test_effective_threads
