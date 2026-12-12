#include "ifx_compat.h"
program test_forward_memo
  !! Regression checks for the memoised single-direction forward pass.
  use diffstruc
  implicit none

  integer :: failures

  failures = 0
  call check_memo(failures)
  if(failures /= 0) error stop 'forward memo checks failed'
  write(*,'(A)') 'forward memo checks passed'

contains

  subroutine check_memo(fail)
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE, target :: x
    type(array_type), pointer :: f, d1, d2, dd
    real(real32) :: h, x1, x2, fd1, fd2, fd11, toll, rel_toll

    x1 = 0.7_real32
    x2 = -0.4_real32
    h = 1.0e-3_real32
    toll = 5.0e-2_real32
    rel_toll = 2.0e-4_real32

    ! Reference values are computed before the main graph because the helpers
    ! reset the default context after each evaluation.
    fd1 = (eval_f(x1 + h, x2) - eval_f(x1 - h, x2)) / (2.0_real32 * h)
    fd2 = (eval_f(x1, x2 + h) - eval_f(x1, x2 - h)) / (2.0_real32 * h)
    fd11 = (deriv_e1(x1 + h, x2) - deriv_e1(x1 - h, x2)) / (2.0_real32 * h)

    call x%allocate(array_shape=[2, 1])
    x%is_temporary = .false.
    x%val(:, 1) = [x1, x2]
    call x%set_requires_grad(.true.)
    call build_f(x, f)

    call x%set_direction([1.0_real32, 0.0_real32])
    d1 => f%grad_forward(x)
    call x%set_direction([0.0_real32, 1.0_real32])
    d2 => f%grad_forward(x)

    if(abs(d1%val(1, 1) - fd1) > toll) then
       write(*,'(A,ES12.4,A,ES12.4)') 'memo d/dx1 mismatch: ', &
            d1%val(1, 1), ' vs finite difference ', fd1
       fail = fail + 1
    end if
    if(abs(d2%val(1, 1) - fd2) > toll) then
       write(*,'(A,ES12.4,A,ES12.4)') 'memo d/dx2 mismatch: ', &
            d2%val(1, 1), ' vs finite difference ', fd2
       fail = fail + 1
    end if

    ! Differentiate the first derivative again. This must use a fresh cache
    ! generation and still reproduce the second directional derivative.
    call x%set_direction([1.0_real32, 0.0_real32])
    dd => d1%grad_forward(x)
    if(abs(dd%val(1, 1) - fd11) > rel_toll * max(1.0_real32, abs(fd11))) then
       write(*,'(A,ES12.4,A,ES12.4)') 'memo second derivative mismatch: ', &
            dd%val(1, 1), ' vs finite difference ', fd11
       fail = fail + 1
    end if

    call reset_default_context()
  end subroutine check_memo


  subroutine build_f(x, f)
    !! A shared graph with multiple paths through s, t, u and v.
    type(array_type), intent(inout), target :: x
    type(array_type), pointer :: s, t, u, v, f

    s => x * x
    t => s + x
    u => t * t + s * t
    v => u * u + u + s
    f => sum(v * v) + sum(u * u) + sum(s)
    f%is_temporary = .false.
  end subroutine build_f


  real(real32) function eval_f(x1, x2) result(y)
    real(real32), intent(in) :: x1, x2
#ifdef __INTEL_LLVM_COMPILER
    type(array_type), pointer :: x
#else
    type(array_type), target :: x
#endif
    type(array_type), pointer :: f

#ifdef __INTEL_LLVM_COMPILER
    allocate(x)
#endif
    call x%allocate(array_shape=[2, 1])
    x%is_temporary = .false.
    x%val(:, 1) = [x1, x2]
    call build_f(x, f)
    y = f%val(1, 1)
#ifdef __INTEL_LLVM_COMPILER
    deallocate(x)
#endif
    call reset_default_context()
  end function eval_f


  real(real32) function deriv_e1(x1, x2) result(g)
    real(real32), intent(in) :: x1, x2
#ifdef __INTEL_LLVM_COMPILER
    type(array_type), pointer :: x
#else
    type(array_type), target :: x
#endif
    type(array_type), pointer :: f, d

#ifdef __INTEL_LLVM_COMPILER
    allocate(x)
#endif
    call x%allocate(array_shape=[2, 1])
    x%is_temporary = .false.
    x%val(:, 1) = [x1, x2]
    call x%set_requires_grad(.true.)
    call build_f(x, f)
    call x%set_direction([1.0_real32, 0.0_real32])
    d => f%grad_forward(x)
    g = d%val(1, 1)
#ifdef __INTEL_LLVM_COMPILER
    deallocate(x)
#endif
    call reset_default_context()
  end function deriv_e1

end program test_forward_memo
