#include "ifx_compat.h"
program test_forward_multi
  !! Regression checks for multi-direction forward-mode differentiation.
  use diffstruc
  implicit none

  integer :: failures

  failures = 0
  call check_multi(failures)
  call check_single_fallback(failures)
  call check_sample_dependent_forward(failures)
  if(failures /= 0) error stop 'forward multi checks failed'
  write(*,'(A)') 'forward multi checks passed'

contains

  subroutine check_multi(fail)
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE, target :: x
    type(array_type), pointer :: f, d1, d2, dd
#ifdef __INTEL_LLVM_COMPILER
    type(array_type), dimension(:), pointer :: derivs
#else
    type(array_type), dimension(:), allocatable :: derivs
#endif
    real(real32) :: h, x1, x2, fd, toll

    x1 = 0.7_real32
    x2 = -0.4_real32
    h = 1.0e-3_real32
    toll = 2.0e-2_real32

    ! Evaluate the finite-difference reference before building the main graph,
    ! because the helper resets the default context after each evaluation.
    fd = (first_deriv_x1(x1 + h, x2) - first_deriv_x1(x1 - h, x2)) / &
         (2.0_real32 * h)

    call x%allocate(array_shape=[2, 1])
    x%is_temporary = .false.
    x%val(:, 1) = [x1, x2]
    call x%set_requires_grad(.true.)
    call x%set_directions(reshape([1.0_real32, 0.0_real32, &
         0.0_real32, 1.0_real32], [2, 2]))

    call build_f(x, f)
#ifdef __INTEL_LLVM_COMPILER
    call copy_derivs(derivs, f%grad_forward_multi(x))
#else
    derivs = f%grad_forward_multi(x)
#endif

    call x%set_direction([1.0_real32, 0.0_real32])
    d1 => f%grad_forward(x)
    call x%set_direction([0.0_real32, 1.0_real32])
    d2 => f%grad_forward(x)

    if(abs(derivs(1)%val(1, 1) - d1%val(1, 1)) > 1.0e-4_real32) then
       write(*,'(A,ES12.4,A,ES12.4)') 'multi d/dx1 mismatch: ', &
            derivs(1)%val(1, 1), ' vs ', d1%val(1, 1)
       fail = fail + 1
    end if
    if(abs(derivs(2)%val(1, 1) - d2%val(1, 1)) > 1.0e-4_real32) then
       write(*,'(A,ES12.4,A,ES12.4)') 'multi d/dx2 mismatch: ', &
            derivs(2)%val(1, 1), ' vs ', d2%val(1, 1)
       fail = fail + 1
    end if

    ! Differentiate the first multi-direction output again in the x1
    ! direction and compare with the finite difference above.
    call x%set_direction([1.0_real32, 0.0_real32])
    dd => derivs(1)%grad_forward(x)
    if(abs(dd%val(1, 1) - fd) > toll) then
       write(*,'(A,ES12.4,A,ES12.4)') 'second derivative mismatch: ', &
            dd%val(1, 1), ' vs finite difference ', fd
       fail = fail + 1
    end if

#ifdef __INTEL_LLVM_COMPILER
    deallocate(derivs)
#endif
    call reset_default_context()
  end subroutine check_multi




  subroutine check_single_fallback(fail)
    !! grad_forward_multi falls back to a single stored direction.
    integer, intent(inout) :: fail
    type(array_type) IFX_TEST_SAVE, target :: x
    type(array_type), pointer :: f, d
#ifdef __INTEL_LLVM_COMPILER
    type(array_type), dimension(:), pointer :: derivs
#else
    type(array_type), dimension(:), allocatable :: derivs
#endif

    call x%allocate(array_shape=[2, 1])
    x%is_temporary = .false.
    x%val(:, 1) = [0.7_real32, -0.4_real32]
    call x%set_requires_grad(.true.)
    call x%set_direction([1.0_real32, 0.0_real32])
    call build_f(x, f)

#ifdef __INTEL_LLVM_COMPILER
    call copy_derivs(derivs, f%grad_forward_multi(x))
#else
    derivs = f%grad_forward_multi(x)
#endif
    d => f%grad_forward(x)
    if(size(derivs) /= 1) then
       write(*,'(A,I0)') 'single fallback produced ', size(derivs)
       fail = fail + 1
    else if(abs(derivs(1)%val(1, 1) - d%val(1, 1)) > 1.0e-4_real32) then
       write(*,'(A,ES12.4,A,ES12.4)') 'single fallback mismatch: ', &
            derivs(1)%val(1, 1), ' vs ', d%val(1, 1)
       fail = fail + 1
    end if
#ifdef __INTEL_LLVM_COMPILER
    deallocate(derivs)
#endif
    call reset_default_context()
  end subroutine check_single_fallback


  subroutine check_sample_dependent_forward(fail)
    !! A sample-dependent output differentiated with respect to a
    !! non-sample-dependent weight reaches the graph-partial reduction path.
    !! Forward directional derivative must match the reverse gradient projected
    !! on the same seed direction.
    integer, intent(inout) :: fail
    real(real32) :: direction(4), forward_dir
    real(real32) :: fd_dir, h, wp(4), wm(4), w0(4)

    direction = [0.3_real32, -0.7_real32, 0.2_real32, 0.5_real32]
    w0 = [0.2_real32, -0.3_real32, 0.7_real32, 0.4_real32]
    h = 1.0e-3_real32
    wp = w0 + h*direction
    wm = w0 - h*direction
    fd_dir = (eval_sample_f(wp) - eval_sample_f(wm)) / (2.0_real32*h)
    forward_dir = forward_grad_w(direction)
    if(abs(forward_dir - fd_dir) > &
         1.0e-4_real32 * max(1.0_real32, abs(fd_dir))) then
       write(*,'(A,ES12.4,A,ES12.4)') 'sample-dependent forward mismatch: ', &
            forward_dir, ' vs finite difference ', fd_dir
       fail = fail + 1
    end if
    call reset_default_context()
  end subroutine check_sample_dependent_forward


  real(real32) function eval_sample_f(wvals) result(value)
    real(real32), intent(in) :: wvals(4)
#ifdef __INTEL_LLVM_COMPILER
    type(array_type), pointer :: w, x
#else
    type(array_type), target :: w, x
#endif
    type(array_type), pointer :: f

#ifdef __INTEL_LLVM_COMPILER
    allocate(w)
    allocate(x)
#endif
    call build_sample_graph(w, x, f, wvals)
    value = f%val(1, 1)
#ifdef __INTEL_LLVM_COMPILER
    deallocate(w)
    deallocate(x)
#endif
  end function eval_sample_f


  real(real32) function forward_grad_w(direction) result(value)
    real(real32), intent(in) :: direction(4)
    type(array_type) IFX_TEST_SAVE, target :: w, x
    type(array_type), pointer :: f, d

    call build_sample_graph(w, x, f)
    call w%set_direction(direction)
    d => f%grad_forward(w)
    value = d%val(1, 1)
  end function forward_grad_w


#ifdef __INTEL_LLVM_COMPILER
  subroutine copy_derivs(dst, src)
    type(array_type), dimension(:), pointer, intent(out) :: dst
    type(array_type), dimension(:), intent(in) :: src
    integer :: i

    allocate(dst(size(src)))
    do i = 1, size(src)
       dst(i) = src(i)
    end do
  end subroutine copy_derivs
#endif


  subroutine build_sample_graph(w, x, f, wvals)
    !! f = sum(m*m), m = matmul(x, w*w), x has three samples and w does not.
    type(array_type), target, intent(inout) :: w, x
    type(array_type), pointer, intent(out) :: f
    real(real32), intent(in), optional :: wvals(4)
    type(array_type), pointer :: w2, m

    call w%allocate(array_shape=[2, 2, 1], sample_dependent=.false., &
         temporary=.false.)
    call x%allocate(array_shape=[2, 3], sample_dependent=.true., &
         temporary=.false.)
    call w%set_requires_grad(.true.)
    if(present(wvals)) then
       w%val(:, 1) = wvals
    else
       w%val(:, 1) = [0.2_real32, -0.3_real32, 0.7_real32, 0.4_real32]
    end if
    x%val = reshape([0.1_real32, 0.2_real32, 0.3_real32, &
         0.4_real32, 0.5_real32, 0.6_real32], [2, 3])
    w2 => w * w
    m => matmul(x, w2)
    f => sum(m * m)
    f%is_temporary = .false.
  end subroutine build_sample_graph


  subroutine build_f(x, f)
    !! f = sum(m*m) + sum(u*u) + sum(t), with m = W*u and shared
    !! intermediate nodes s, t and u.
    type(array_type), intent(inout), target :: x
    type(array_type), pointer :: s, t, u, m, f
    real(real32) :: w(2, 2)

    w = reshape([0.2_real32, -0.3_real32, 0.7_real32, 0.4_real32], [2, 2])
    s => x * x
    t => tanh(s + x)
    u => t * t + s
    m => matmul(w, u)
    f => sum(m * m) + sum(u * u) + sum(t)
    f%is_temporary = .false.
  end subroutine build_f


  real(real32) function first_deriv_x1(x1, x2) result(g)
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
  end function first_deriv_x1

end program test_forward_multi
