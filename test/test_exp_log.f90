#include "ifx_compat.h"
program test_exp_log
  !! Checks that exp/log set their opcodes and that their values and reverse
  !! gradients match the reference functions.
  use coreutils, only: real32
  use diffstruc
  use diffstruc__types, only: op_exp, op_log
  implicit none

  integer :: failures

  failures = 0
  call check_exp(failures)
  call check_log(failures)

  if(failures /= 0) error stop 'exp/log checks failed'
  write(*, '(A)') 'exp/log checks passed'

contains

  subroutine check_exp(fail)
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: x
    type(array_type), pointer :: y, loss
    real(real32) :: expected
    integer :: i

    call x%allocate(array_shape=[3, 1], temporary=.false.)
    x%val(:, 1) = [-1.0_real32, 0.0_real32, 0.75_real32]
    call x%set_requires_grad(.true.)

    y => exp(x)
    if(y%operation_id /= op_exp) then
       write(*, '(A,I0)') ' exp opcode mismatch: ', y%operation_id
       fail = fail + 1
    end if

    do i = 1, size(x%val, 1)
       expected = exp(x%val(i, 1))
       if(abs(y%val(i, 1) - expected) > 1.0e-6_real32) then
          write(*, '(A,I3,2ES12.4)') ' exp value mismatch: ', i, &
               y%val(i, 1), expected
          fail = fail + 1
       end if
    end do

    loss => sum(y)
    loss%is_temporary = .false.
    call loss%grad_reverse()
    do i = 1, size(x%val, 1)
       expected = exp(x%val(i, 1))
       if(abs(x%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*, '(A,I3,2ES12.4)') ' exp gradient mismatch: ', i, &
               x%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call x%deallocate()
  end subroutine check_exp

  subroutine check_log(fail)
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: x
    type(array_type), pointer :: y, loss
    real(real32) :: expected
    integer :: i

    call x%allocate(array_shape=[3, 1], temporary=.false.)
    x%val(:, 1) = [0.5_real32, 1.0_real32, 3.0_real32]
    call x%set_requires_grad(.true.)

    y => log(x)
    if(y%operation_id /= op_log) then
       write(*, '(A,I0)') ' log opcode mismatch: ', y%operation_id
       fail = fail + 1
    end if

    do i = 1, size(x%val, 1)
       expected = log(x%val(i, 1))
       if(abs(y%val(i, 1) - expected) > 1.0e-6_real32) then
          write(*, '(A,I3,2ES12.4)') ' log value mismatch: ', i, &
               y%val(i, 1), expected
          fail = fail + 1
       end if
    end do

    loss => sum(y)
    loss%is_temporary = .false.
    call loss%grad_reverse()
    do i = 1, size(x%val, 1)
       expected = 1.0_real32 / x%val(i, 1)
       if(abs(x%grad%val(i, 1) - expected) > 1.0e-5_real32) then
          write(*, '(A,I3,2ES12.4)') ' log gradient mismatch: ', i, &
               x%grad%val(i, 1), expected
          fail = fail + 1
       end if
    end do

    call loss%nullify_graph()
    call loss%deallocate()
    call x%deallocate()
  end subroutine check_log

end program test_exp_log
