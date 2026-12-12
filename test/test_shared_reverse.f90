#include "ifx_compat.h"
program test_shared_reverse
  !! Regression checks for reverse propagation through shared graph nodes.
  use diffstruc
  implicit none

  integer :: failures

  failures = 0
  call check_shared_scalar(failures)
  call check_shared_chain(failures)

  if(failures /= 0) error stop 'shared reverse checks failed'
  write(*,'(A)') 'shared reverse checks passed'

contains

  subroutine check_shared_scalar(fail)
    !! f = s*s + s with s = x*x, so df/dx = 4*x**3 + 2*x.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: x
    type(array_type), pointer :: s, f
    real(real32) :: g, fd, h, x0

    x0 = 2.0_real32
    h = 1.0e-3_real32

    call x%allocate(array_shape=[1, 1])
    x%is_temporary = .false.
    x%val(1, 1) = x0
    call x%set_requires_grad(.true.)

    s => x * x
    f => s * s + s
    f%is_temporary = .false.

    call f%grad_reverse()
    g = x%grad%val(1, 1)
    if(abs(g - 36.0_real32) > 1.0e-4_real32) then
       write(*,'(A,ES12.4)') 'shared scalar analytic gradient: ', g
       fail = fail + 1
    end if

    fd = (eval_shared_scalar(x0 + h) - eval_shared_scalar(x0 - h)) / &
         (2.0_real32 * h)
    if(abs(fd - g) > 2.0e-2_real32) then
       write(*,'(A,ES12.4,A,ES12.4)') 'shared scalar finite difference: ', fd, &
            ' analytic: ', g
       fail = fail + 1
    end if

    call reset_default_context()
  end subroutine check_shared_scalar


  real(real32) function eval_shared_scalar(x0) result(y)
    real(real32), intent(in) :: x0
#ifdef __INTEL_LLVM_COMPILER
    type(array_type), pointer :: x
#else
    type(array_type) :: x
#endif
    type(array_type), pointer :: s, f

#ifdef __INTEL_LLVM_COMPILER
    allocate(x)
#endif
    call x%allocate(array_shape=[1, 1])
    x%is_temporary = .false.
    x%val(1, 1) = x0
    s => x * x
    f => s * s + s
    y = f%val(1, 1)
#ifdef __INTEL_LLVM_COMPILER
    deallocate(x)
#endif
    call reset_default_context()
  end function eval_shared_scalar


  subroutine check_shared_chain(fail)
    !! A larger DAG where every intermediate has several consumers.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE :: x
    type(array_type), pointer :: a, b, c, d, f
    real(real32) :: g, fd, h, x0

    x0 = 0.3_real32
    h = 1.0e-3_real32

    call x%allocate(array_shape=[1, 1])
    x%is_temporary = .false.
    x%val(1, 1) = x0
    call x%set_requires_grad(.true.)

    a => x * x
    b => a * a + a
    c => b * b + b + a
    d => c * c + c + b
    f => d * d + d + c
    f%is_temporary = .false.

    call f%grad_reverse()
    g = x%grad%val(1, 1)

    fd = (eval_shared_chain(x0 + h) - eval_shared_chain(x0 - h)) / &
         (2.0_real32 * h)
    if(abs(fd - g) > 2.0e-2_real32) then
       write(*,'(A,ES12.4,A,ES12.4)') 'shared chain finite difference: ', fd, &
            ' analytic: ', g
       fail = fail + 1
    end if

    call reset_default_context()
  end subroutine check_shared_chain


  real(real32) function eval_shared_chain(x0) result(y)
    real(real32), intent(in) :: x0
#ifdef __INTEL_LLVM_COMPILER
    type(array_type), pointer :: x
#else
    type(array_type) :: x
#endif
    type(array_type), pointer :: a, b, c, d, f

#ifdef __INTEL_LLVM_COMPILER
    allocate(x)
#endif
    call x%allocate(array_shape=[1, 1])
    x%is_temporary = .false.
    x%val(1, 1) = x0
    a => x * x
    b => a * a + a
    c => b * b + b + a
    d => c * c + c + b
    f => d * d + d + c
    y = f%val(1, 1)
#ifdef __INTEL_LLVM_COMPILER
    deallocate(x)
#endif
    call reset_default_context()
  end function eval_shared_chain

end program test_shared_reverse
