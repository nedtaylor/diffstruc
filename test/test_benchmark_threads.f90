#include "ifx_compat.h"
program test_benchmark_threads
  !! Thread-scaling benchmark for the OpenMP kernels.
  !!
  !! The size sweep starts at 64 KiB per node and ends at 32 MiB, so the small
  !! sizes show where the per-node parallel regions stop paying off and the
  !! large sizes show the steady-state scaling.  Run it under different
  !! `OMP_NUM_THREADS` values (`OMP_NUM_THREADS=4 fpm test
  !! test_benchmark_threads`, after building with
  !! `fpm build --profile release --flag "-fopenmp"`) and compare the reported
  !! times; the checksum column must not change.
  !!
  !! Chains:
  !!   A - loss = sum((W*x+b)^2)
  !!   B - loss = sum(tanh(W2*(W1*x+b1)+b2))
  !!
  !! Columns after the whole-iteration time are the separately timed forward
  !! construction, the loss `sum`, and `grad_reverse` of the fastest iteration.
  !! The whole-iteration time includes graph teardown.  A first argument `bw`
  !! selects the raw elementwise/reduction bandwidth mode instead.
  use coreutils, only: real32
  use diffstruc
#ifdef _OPENMP
  use omp_lib, only: omp_get_max_threads
#endif
  implicit none

  integer, parameter :: N_SIZES = 5
  integer, parameter :: DIMS(N_SIZES) = [256, 512, 1024, 2048, 2048]
  integer, parameter :: BATCHES(N_SIZES) = [256, 512, 1024, 2048, 4096]

  integer :: s, d, batch, threads, seed_size
  integer, allocatable :: seed_vals(:)
  character(len=16) :: mode

#ifdef _OPENMP
  threads = omp_get_max_threads()
#else
  threads = 1
#endif

  call get_command_argument(1, mode)
  if(trim(mode) == 'bw') then
     write(*, '(A,I0)') "threads: ", threads
     call run_bw()
     stop
  end if

  call random_seed(size=seed_size)
  allocate(seed_vals(seed_size))
  seed_vals = 42
  call random_seed(put=seed_vals)
  write(*, '(A,I0)') "threads: ", threads
  write(*, '(A6,A8,A10,A6,2X,A12,2X,A14,2X,A10,A10,A10)') &
       "dim", "batch", "elem", "chain", "ms", "checksum", &
       "fwd_ms", "sum_ms", "rev_ms"
  write(*, '(A)') repeat('-', 106)

  do s = 1, N_SIZES
     d = DIMS(s)
     batch = BATCHES(s)
     call bench_a(d, batch)
     call bench_b(d, batch)
  end do

contains

  subroutine run_bw()
    !! Raw bandwidth roofline: one elementwise pass and one column reduction.
    integer :: s, d, batch, elem, reps, r
    real(real32), allocatable :: x(:,:), y(:,:), out(:,:), colsum(:)
    real(8) :: t0, t1, best_ew, best_sum, ms, bytes
    real(real32) :: chk

    write(*, '(A6,A8,A10,A6,2X,A12,2X,A10,2X,A14)') &
         "dim", "batch", "elem", "pass", "ms", "GB/s", "checksum"
    write(*, '(A)') repeat('-', 72)
    do s = 1, N_SIZES
       d = DIMS(s)
       batch = BATCHES(s)
       elem = d*batch
       allocate(x(d, batch), y(d, batch), out(d, batch), colsum(batch))
       x = 0.5_real32
       y = 0.25_real32
       out = 0.0_real32
       colsum = 0.0_real32
       reps = reps_for(elem)
       best_ew = huge(1.0_8)
       best_sum = huge(1.0_8)
       ! Iteration 0 is the warm-up.
       do r = 0, reps
          t0 = wall_clock()
          call bw_elementwise(out, x, y, d, batch, threads)
          t1 = wall_clock()
          if(r > 0) then
             ms = (t1 - t0) * 1000.0_8
             if(ms < best_ew) best_ew = ms
          end if
          t0 = wall_clock()
          call bw_sum_columns(colsum, x, d, batch, threads)
          t1 = wall_clock()
          if(r > 0) then
             ms = (t1 - t0) * 1000.0_8
             if(ms < best_sum) best_sum = ms
          end if
       end do
       chk = out(1, 1) + colsum(1)
       bytes = real(3*elem, 8) * 4.0_8
       write(*, '(I6,I8,I10,A6,2X,F12.3,2X,F10.3,2X,ES14.6)') &
            d, batch, elem, "ew", best_ew, bytes / (best_ew * 1.0e6_8), chk
       bytes = real(elem + batch, 8) * 4.0_8
       write(*, '(I6,I8,I10,A6,2X,F12.3,2X,F10.3,2X,ES14.6)') &
            d, batch, elem, "sum", best_sum, bytes / (best_sum * 1.0e6_8), chk
       deallocate(x, y, out, colsum)
    end do
  end subroutine run_bw

  subroutine bw_elementwise(out, x, y, n, ns, nth)
    integer, intent(in) :: n, ns, nth
    real(real32), dimension(:,:), intent(out) :: out
    real(real32), dimension(:,:), intent(in) :: x, y
    integer :: i, s
    !$omp parallel do if(nth > 1) num_threads(nth) schedule(static)
    do s = 1, ns
       !$omp simd
       do i = 1, n
          out(i,s) = 0.5_real32 * x(i,s) + y(i,s)
       end do
    end do
  end subroutine bw_elementwise

  subroutine bw_sum_columns(out, values, n, ns, nth)
    integer, intent(in) :: n, ns, nth
    real(real32), dimension(:), intent(out) :: out
    real(real32), dimension(:,:), intent(in) :: values
    integer :: i, s
    real(real32) :: acc0, acc1, acc2, acc3
    !$omp parallel do if(nth > 1) num_threads(nth) schedule(static)
    do s = 1, ns
       acc0 = 0.0_real32
       acc1 = 0.0_real32
       acc2 = 0.0_real32
       acc3 = 0.0_real32
       do i = 1, n-3, 4
          acc0 = acc0 + values(i,s)
          acc1 = acc1 + values(i+1,s)
          acc2 = acc2 + values(i+2,s)
          acc3 = acc3 + values(i+3,s)
       end do
       do i = 1+4*(n/4), n
          acc0 = acc0 + values(i,s)
       end do
       out(s) = ((acc0 + acc1) + (acc2 + acc3))
    end do
  end subroutine bw_sum_columns

  integer function reps_for(elem) result(n)
    !! Fewer repetitions once one node exceeds a few MiB.
    integer, intent(in) :: elem
    if (elem <= 1024*1024) then
       n = 5
    else if (elem <= 2048*2048) then
       n = 4
    else
       n = 3
    end if
  end function reps_for

  function wall_clock() result(t)
    real(8) :: t
    integer(8) :: c0, rate
    call system_clock(c0, rate)
    t = real(c0, 8) / real(rate, 8)
  end function wall_clock

  subroutine bench_a(d, batch)
    integer, intent(in) :: d, batch
    type(array_type) IFX_TEST_SAVE :: w, x, b
    type(array_type), pointer :: y, loss
    real(8) :: t0, t1, t2, t3, t4, whole, fwd, red, rev
    real(8) :: best_whole, best_fwd, best_sum, best_rev
    real(real32) :: chk
    integer :: r, reps

    call w%allocate(array_shape=[d, 1], sample_dependent=.false., &
         temporary=.false.)
    call x%allocate(array_shape=[d, batch], sample_dependent=.true., &
         temporary=.false.)
    call b%allocate(array_shape=[d, 1], sample_dependent=.false., &
         temporary=.false.)
    call w%set_requires_grad(.true.)
    call x%set_requires_grad(.true.)
    call b%set_requires_grad(.true.)
    call random_number(w%val); w%val = w%val * 0.1_real32
    call random_number(x%val)
    call random_number(b%val); b%val = b%val * 0.01_real32

    reps = reps_for(d*batch)
    chk = 0.0_real32
    best_whole = huge(1.0_8)
    best_fwd = 0.0_8
    best_sum = 0.0_8
    best_rev = 0.0_8
    ! Iteration 0 is the warm-up and is not timed.
    do r = 0, reps
       t0 = wall_clock()
       y => squared(w * x + b)
       t1 = wall_clock()
       loss => sum(y)
       t2 = wall_clock()
       loss%is_temporary = .false.
       call loss%grad_reverse()
       t3 = wall_clock()
       if (r > 0) then
          chk = chk + x%grad%val(1,1)
       end if
       call loss%nullify_graph()
       t4 = wall_clock()
       if (r > 0) then
          whole = (t4 - t0) * 1000.0_8
          fwd = (t1 - t0) * 1000.0_8
          red = (t2 - t1) * 1000.0_8
          rev = (t3 - t2) * 1000.0_8
          if (whole < best_whole) then
             best_whole = whole
             best_fwd = fwd
             best_sum = red
             best_rev = rev
          end if
       end if
    end do
    call report(d, batch, "A", best_whole, chk, best_fwd, best_sum, best_rev)

    call w%deallocate(); call x%deallocate(); call b%deallocate()
  end subroutine bench_a

  subroutine bench_b(d, batch)
    integer, intent(in) :: d, batch
    type(array_type) IFX_TEST_SAVE :: w1, w2, x, b1, b2
    type(array_type), pointer :: y, loss, h
    real(8) :: t0, t1, t2, t3, t4, whole, fwd, red, rev
    real(8) :: best_whole, best_fwd, best_sum, best_rev
    real(real32) :: chk
    integer :: r, reps

    call w1%allocate(array_shape=[d, 1], sample_dependent=.false., &
         temporary=.false.)
    call w2%allocate(array_shape=[d, 1], sample_dependent=.false., &
         temporary=.false.)
    call x%allocate(array_shape=[d, batch], sample_dependent=.true., &
         temporary=.false.)
    call b1%allocate(array_shape=[d, 1], sample_dependent=.false., &
         temporary=.false.)
    call b2%allocate(array_shape=[d, 1], sample_dependent=.false., &
         temporary=.false.)
    call w1%set_requires_grad(.true.)
    call w2%set_requires_grad(.true.)
    call x%set_requires_grad(.true.)
    call b1%set_requires_grad(.true.)
    call b2%set_requires_grad(.true.)
    call random_number(w1%val); w1%val = w1%val * 0.1_real32
    call random_number(w2%val); w2%val = w2%val * 0.1_real32
    call random_number(x%val)
    call random_number(b1%val); b1%val = b1%val * 0.01_real32
    call random_number(b2%val); b2%val = b2%val * 0.01_real32

    reps = reps_for(d*batch)
    chk = 0.0_real32
    best_whole = huge(1.0_8)
    best_fwd = 0.0_8
    best_sum = 0.0_8
    best_rev = 0.0_8
    ! Iteration 0 is the warm-up and is not timed.
    do r = 0, reps
       t0 = wall_clock()
       h => w1 * x + b1
       y => tanh(w2 * h + b2)
       t1 = wall_clock()
       loss => sum(y)
       t2 = wall_clock()
       loss%is_temporary = .false.
       call loss%grad_reverse()
       t3 = wall_clock()
       if (r > 0) then
          chk = chk + x%grad%val(1,1)
       end if
       call loss%nullify_graph()
       t4 = wall_clock()
       if (r > 0) then
          whole = (t4 - t0) * 1000.0_8
          fwd = (t1 - t0) * 1000.0_8
          red = (t2 - t1) * 1000.0_8
          rev = (t3 - t2) * 1000.0_8
          if (whole < best_whole) then
             best_whole = whole
             best_fwd = fwd
             best_sum = red
             best_rev = rev
          end if
       end if
    end do
    call report(d, batch, "B", best_whole, chk, best_fwd, best_sum, best_rev)

    call w1%deallocate(); call w2%deallocate(); call x%deallocate()
    call b1%deallocate(); call b2%deallocate()
  end subroutine bench_b

  subroutine report(d, batch, chain, ms, chk, fwd, red, rev)
    integer, intent(in) :: d, batch
    character(len=*), intent(in) :: chain
    real(8), intent(in) :: ms, fwd, red, rev
    real(real32), intent(in) :: chk

    write(*, '(I6,I8,I10,A6,2X,F12.3,2X,ES14.6,2X,F10.3,2X,F10.3,2X,F10.3)') &
         d, batch, d*batch, chain, ms, chk, fwd, red, rev
  end subroutine report

end program test_benchmark_threads
