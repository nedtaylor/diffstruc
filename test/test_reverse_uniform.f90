#include "ifx_compat.h"
program test_reverse_uniform
  !! Regression checks for mixed sample dependence in reverse mode and for the
  !! uniform `sum(...)` fast path.
  use coreutils, only: real32
  use diffstruc
  implicit none

  integer :: failures

  failures = 0
  call check_mixed_multiply(failures)
  call check_scalar_broadcast(failures)
  call check_direction_multiply(failures)
  call check_direction_multiply_right(failures)
  call check_sum_square(failures, .true.)
  call check_sum_square(failures, .false.)
  call check_row_broadcast(failures)
  call check_scalar_gradient(failures)
  call check_sum_scalar_gradient(failures)
  call check_shared_sum(failures)
  call check_sum_variable(failures)

  if(failures /= 0) error stop 'reverse uniform checks failed'
  write(*,'(A)') 'reverse uniform checks passed'

contains

  subroutine fill_inputs(w, x)
    !! Deterministic, non-trivial values for both operands.
    type(array_type), intent(inout) :: w, x
    integer :: i, s

    call w%allocate(array_shape=[4, 1], sample_dependent=.false., &
         temporary=.false.)
    call x%allocate(array_shape=[4, 3], sample_dependent=.true., &
         temporary=.false.)
    do i = 1, size(w%val, 1)
       w%val(i, 1) = 0.5_real32 * real(i, real32) - 1.25_real32
    end do
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          x%val(i, s) = 0.1_real32 * real(i, real32) + &
               0.05_real32 * real(s, real32) - 0.2_real32
       end do
    end do
    call w%set_requires_grad(.true.)
    call x%set_requires_grad(.true.)
  end subroutine fill_inputs

  subroutine check_mixed_multiply(fail)
    !! y = w * x with w constant over samples; check values and gradients.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: w, x
    type(array_type), pointer :: y, loss
    real(real32) :: expected
    integer :: i, s

    call fill_inputs(w, x)

    y => w * x
    do s = 1, size(x%val, 2)
       do i = 1, size(w%val, 1)
          expected = w%val(i, 1) * x%val(i, s)
          if(abs(y%val(i, s) - expected) > 1.0e-6_real32) then
             write(*,'(A,2I3,2ES12.4)') ' multiply value mismatch: ', i, s, &
                  y%val(i, s), expected
             fail = fail + 1
          end if
       end do
    end do

    loss => sum(y)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    do i = 1, size(w%val, 1)
       expected = 0.0_real32
       do s = 1, size(x%val, 2)
          expected = expected + x%val(i, s)
       end do
       if(abs(w%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*,'(A,I3,2ES12.4)') ' w gradient mismatch: ', i, &
               w%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          if(abs(x%grad%val(i, s) - w%val(i, 1)) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' x gradient mismatch: ', i, s, &
                  x%grad%val(i, s), w%val(i, 1)
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call w%deallocate()
    call x%deallocate()
  end subroutine check_mixed_multiply

  subroutine check_scalar_broadcast(fail)
    !! [1,1] operands are scalars even though allocate_array leaves is_scalar
    !! false; they must broadcast in either operand order.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: s, w, x
    type(array_type), pointer :: y, z, q
    real(real32) :: expected, wsum
    integer :: i, j

    call fill_inputs(w, x)
    call s%allocate(array_shape=[1, 1], sample_dependent=.false., &
         temporary=.false.)
    s%val(1, 1) = 2.0_real32

    y => s * x
    z => x * s
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          expected = 2.0_real32 * x%val(i, j)
          if(abs(y%val(i, j) - expected) > 1.0e-6_real32) then
             write(*,'(A,2I3,2ES12.4)') ' s*x value mismatch: ', i, j, &
                  y%val(i, j), expected
             fail = fail + 1
          end if
          if(abs(z%val(i, j) - expected) > 1.0e-6_real32) then
             write(*,'(A,2I3,2ES12.4)') ' x*s value mismatch: ', i, j, &
                  z%val(i, j), expected
             fail = fail + 1
          end if
       end do
    end do

    q => sum(w) * x
    wsum = sum(w%val)
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          expected = wsum * x%val(i, j)
          if(abs(q%val(i, j) - expected) > 1.0e-6_real32) then
             write(*,'(A,2I3,2ES12.4)') ' sum(w)*x value mismatch: ', i, j, &
                  q%val(i, j), expected
             fail = fail + 1
          end if
       end do
    end do

    call w%deallocate()
    call x%deallocate()
    call s%deallocate()
  end subroutine check_scalar_broadcast

  subroutine check_direction_multiply(fail)
    !! A direction seed skips the fused reverse path; the non-sum multiply
    !! partial must still use the sample-dependent operand per sample.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: w, x
    type(array_type), pointer :: loss
    real(real32), dimension(4) :: direction
    real(real32) :: expected
    integer :: i, s

    call fill_inputs(w, x)
    direction = [1.0_real32, 2.0_real32, 3.0_real32, 4.0_real32]
    call w%set_direction(direction)

    loss => sum(w * x)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    do i = 1, size(w%val, 1)
       expected = 0.0_real32
       do s = 1, size(x%val, 2)
          expected = expected + x%val(i, s)
       end do
       expected = direction(i) * expected
       if(abs(w%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*,'(A,I3,2ES12.4)') ' direction w gradient mismatch: ', i, &
               w%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          if(abs(x%grad%val(i, s) - w%val(i, 1)) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' direction x gradient mismatch: ', i, s, &
                  x%grad%val(i, s), w%val(i, 1)
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call w%deallocate()
    call x%deallocate()
  end subroutine check_direction_multiply

  subroutine check_direction_multiply_right(fail)
    !! Mirror case: the direction sits on the non-sample-dependent right
    !! operand, so the right partial must use the sample-dependent left
    !! operand's full element-wise branch.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: w, x
    type(array_type), pointer :: loss
    real(real32), dimension(4) :: direction
    real(real32) :: expected
    integer :: i, s

    call w%allocate(array_shape=[4, 3], sample_dependent=.true., &
         temporary=.false.)
    call x%allocate(array_shape=[4, 1], sample_dependent=.false., &
         temporary=.false.)
    do s = 1, size(w%val, 2)
       do i = 1, size(w%val, 1)
          w%val(i, s) = 0.1_real32 * real(i, real32) + &
               0.05_real32 * real(s, real32) - 0.2_real32
       end do
    end do
    do i = 1, size(x%val, 1)
       x%val(i, 1) = 0.5_real32 * real(i, real32) - 1.25_real32
    end do
    call w%set_requires_grad(.true.)
    call x%set_requires_grad(.true.)

    direction = [1.0_real32, 2.0_real32, 3.0_real32, 4.0_real32]
    call x%set_direction(direction)

    loss => sum(w * x)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    do i = 1, size(x%val, 1)
       expected = 0.0_real32
       do s = 1, size(w%val, 2)
          expected = expected + w%val(i, s)
       end do
       expected = direction(i) * expected
       if(abs(x%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*,'(A,I3,2ES12.4)') ' direction right x gradient mismatch: ', &
               i, x%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do
    do s = 1, size(w%val, 2)
       do i = 1, size(w%val, 1)
          if(abs(w%grad%val(i, s) - x%val(i, 1)) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' direction right w gradient mismatch: ', &
                  i, s, w%grad%val(i, s), x%val(i, 1)
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call w%deallocate()
    call x%deallocate()
  end subroutine check_direction_multiply_right

  subroutine check_sum_square(fail, bracketed)
    !! loss = sum((w*x)**2), either bracketed or via an explicit temporary.
    integer, intent(inout) :: fail
    logical, intent(in) :: bracketed
    type(array_type) IFX_TEST_SAVE :: w, x
    type(array_type), pointer :: t, y, loss
    real(real32) :: prod, expected
    integer :: i, s

    call fill_inputs(w, x)

    if(bracketed) then
       y => (w * x)**2
    else
       t => w * x
       y => t**2
    end if

    loss => sum(y)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    do i = 1, size(w%val, 1)
       expected = 0.0_real32
       do s = 1, size(x%val, 2)
          prod = w%val(i, 1) * x%val(i, s)
          expected = expected + 2.0_real32 * prod * x%val(i, s)
       end do
       if(abs(w%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*,'(A,L2,A,I3,2ES12.4)') ' sum square w gradient mismatch (', &
               bracketed, '): ', i, w%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          prod = w%val(i, 1) * x%val(i, s)
          expected = 2.0_real32 * prod * w%val(i, 1)
          if(abs(x%grad%val(i, s) - expected) > 1.0e-5_real32) then
             write(*,'(A,L2,A,2I3,2ES12.4)') ' sum square x gradient mismatch (', &
                  bracketed, '): ', i, s, x%grad%val(i, s), expected
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call w%deallocate()
    call x%deallocate()
  end subroutine check_sum_square

  subroutine check_row_broadcast(fail)
    !! y = x*r where r is a [1,1] element over samples (row broadcast).
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: x, r
    type(array_type), pointer :: y, loss
    real(real32) :: expected
    integer :: i, s

    call x%allocate(array_shape=[4, 3], sample_dependent=.true., &
         temporary=.false.)
    call r%allocate(array_shape=[1, 3], sample_dependent=.true., &
         temporary=.false.)
    do s = 1, size(x%val, 2)
       r%val(1, s) = 0.5_real32 * real(s, real32) - 0.25_real32
       do i = 1, size(x%val, 1)
          x%val(i, s) = 0.1_real32 * real(i, real32) + &
               0.05_real32 * real(s, real32) - 0.2_real32
       end do
    end do
    call x%set_requires_grad(.true.)
    call r%set_requires_grad(.true.)

    y => x * r
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          expected = x%val(i, s) * r%val(1, s)
          if(abs(y%val(i, s) - expected) > 1.0e-6_real32) then
             write(*,'(A,2I3,2ES12.4)') ' row broadcast value mismatch: ', i, s, &
                  y%val(i, s), expected
             fail = fail + 1
          end if
       end do
    end do

    loss => sum(y)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          if(abs(x%grad%val(i, s) - r%val(1, s)) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' row broadcast x gradient mismatch: ', &
                  i, s, x%grad%val(i, s), r%val(1, s)
             fail = fail + 1
          end if
       end do
       expected = 0.0_real32
       do i = 1, size(x%val, 1)
          expected = expected + x%val(i, s)
       end do
       if(abs(r%grad%val(1, s) - expected) > 1.0e-5_real32) then
          write(*,'(A,I3,2ES12.4)') ' row broadcast r gradient mismatch: ', s, &
               r%grad%val(1, s), expected
          fail = fail + 1
       end if
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call x%deallocate()
    call r%deallocate()
  end subroutine check_row_broadcast

  subroutine check_scalar_gradient(fail)
    !! loss = sum(s*x) with a user-allocated [1,1] scalar s.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: s, x
    type(array_type), pointer :: loss
    real(real32) :: expected
    integer :: i, j

    call s%allocate(array_shape=[1, 1], sample_dependent=.false., &
         temporary=.false.)
    call x%allocate(array_shape=[4, 3], sample_dependent=.true., &
         temporary=.false.)
    s%val(1, 1) = 2.0_real32
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          x%val(i, j) = 0.1_real32 * real(i, real32) + &
               0.05_real32 * real(j, real32) - 0.2_real32
       end do
    end do
    call s%set_requires_grad(.true.)
    call x%set_requires_grad(.true.)

    loss => sum(s * x)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    expected = 0.0_real32
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          expected = expected + x%val(i, j)
       end do
    end do
    if(abs(s%grad%val(1, 1) - expected) > 1.0e-5_real32) then
       write(*,'(A,2ES12.4)') ' scalar s gradient mismatch: ', &
            s%grad%val(1, 1), expected
       fail = fail + 1
    end if
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          if(abs(x%grad%val(i, j) - 2.0_real32) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' scalar x gradient mismatch: ', i, j, &
                  x%grad%val(i, j), 2.0_real32
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call s%deallocate()
    call x%deallocate()
  end subroutine check_scalar_gradient

  subroutine check_sum_scalar_gradient(fail)
    !! loss = sum(sum(w)*x): the reduced sum is a scalar even though it is not
    !! flagged as one.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: w, x
    type(array_type), pointer :: loss
    real(real32) :: expected, wsum
    integer :: i, j

    call w%allocate(array_shape=[4, 1], sample_dependent=.false., &
         temporary=.false.)
    call x%allocate(array_shape=[4, 3], sample_dependent=.true., &
         temporary=.false.)
    do i = 1, size(w%val, 1)
       w%val(i, 1) = 0.5_real32 * real(i, real32) - 1.25_real32
    end do
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          x%val(i, j) = 0.1_real32 * real(i, real32) + &
               0.05_real32 * real(j, real32) - 0.2_real32
       end do
    end do
    call w%set_requires_grad(.true.)
    call x%set_requires_grad(.true.)

    loss => sum(sum(w) * x)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    expected = 0.0_real32
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          expected = expected + x%val(i, j)
       end do
    end do
    do i = 1, size(w%val, 1)
       if(abs(w%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*,'(A,I3,2ES12.4)') ' sum scalar w gradient mismatch: ', i, &
               w%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do
    wsum = sum(w%val)
    do j = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          if(abs(x%grad%val(i, j) - wsum) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' sum scalar x gradient mismatch: ', i, j, &
                  x%grad%val(i, j), wsum
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call w%deallocate()
    call x%deallocate()
  end subroutine check_sum_scalar_gradient

  subroutine check_shared_sum(fail)
    !! loss = sum(t)+sum(t) with a shared sample-dependent intermediate t.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: w, x
    type(array_type), pointer :: t, loss
    real(real32) :: expected
    integer :: i, s

    call w%allocate(array_shape=[4, 1], sample_dependent=.false., &
         temporary=.false.)
    call x%allocate(array_shape=[4, 3], sample_dependent=.true., &
         temporary=.false.)
    do i = 1, size(w%val, 1)
       w%val(i, 1) = 0.5_real32 * real(i, real32) - 1.25_real32
    end do
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          x%val(i, s) = 0.1_real32 * real(i, real32) + &
               0.05_real32 * real(s, real32) - 0.2_real32
       end do
    end do
    call w%set_requires_grad(.true.)
    call x%set_requires_grad(.true.)

    t => w * x
    loss => sum(t) + sum(t)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    do i = 1, size(w%val, 1)
       expected = 0.0_real32
       do s = 1, size(x%val, 2)
          expected = expected + x%val(i, s)
       end do
       expected = 2.0_real32 * expected
       if(abs(w%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*,'(A,I3,2ES12.4)') ' shared sum w gradient mismatch: ', i, &
               w%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          expected = 2.0_real32 * w%val(i, 1)
          if(abs(x%grad%val(i, s) - expected) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' shared sum x gradient mismatch: ', i, s, &
                  x%grad%val(i, s), expected
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call w%deallocate()
    call x%deallocate()
  end subroutine check_shared_sum

  subroutine check_sum_variable(fail)
    !! loss = sum(x) must keep the full per-sample gradient of x.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: x
    type(array_type), pointer :: loss
    integer :: i, s

    call x%allocate(array_shape=[4, 3], sample_dependent=.true., &
         temporary=.false.)
    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          x%val(i, s) = 0.1_real32 * real(i, real32) + &
               0.05_real32 * real(s, real32) - 0.2_real32
       end do
    end do
    call x%set_requires_grad(.true.)

    loss => sum(x)
    loss%is_temporary = .false.
    call loss%grad_reverse()

    do s = 1, size(x%val, 2)
       do i = 1, size(x%val, 1)
          if(abs(x%grad%val(i, s) - 1.0_real32) > 1.0e-5_real32) then
             write(*,'(A,2I3,2ES12.4)') ' sum variable x gradient mismatch: ', i, s, &
                  x%grad%val(i, s), 1.0_real32
             fail = fail + 1
          end if
       end do
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call x%deallocate()
  end subroutine check_sum_variable

end program test_reverse_uniform
