submodule(diffstruc__operations_maths) diffstruc__operations_maths_sub
  !! Submodule containing implementations of maths operations.
  use coreutils, only: pi
  use diffstruc__kernels, only: reduce_samples
  use diffstruc__types, only: canonical, constant_node, &
       set_operation, &
       operator(+), operator(-), operator(*), operator(/), operator(**), exp
  use diffstruc__threads, only: kernel_team

  real(real32), parameter :: inv_log10 = 1.0_real32 / log(10._real32)

contains

!###############################################################################
  module function abs_array(a) result(c)
    !! Square root function for autodiff arrays
    implicit none
    class(array_type), intent(in), target :: a
    type(array_type), pointer :: c

    c => a%create_result()
    c%val = abs(a%val)

    c%get_partial_left => get_partial_abs
    c%get_partial_left_val => get_partial_abs_val
    if(a%requires_grad) then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'abs')
       c%left_operand => canonical(a)
    end if
  end function abs_array
!-------------------------------------------------------------------------------
  function get_partial_abs(this, upstream_grad) result(output)
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    output = upstream_grad * sign(1._real32, this)

  end function get_partial_abs
!-------------------------------------------------------------------------------
  pure subroutine get_partial_abs_val(this, upstream_grad, output)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = sign(1._real32, this%val) * upstream_grad

  end subroutine get_partial_abs_val
!###############################################################################


!###############################################################################
  module function sqrt_array(a) result(c)
    !! Square root function for autodiff arrays
    implicit none
    class(array_type), intent(in), target :: a
    type(array_type), pointer :: c

    c => a%create_result()
    c%val = sqrt(a%val)

    c%get_partial_left => get_partial_sqrt
    c%get_partial_left_val => get_partial_sqrt_val
    if(a%requires_grad) then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'sqrt')
       c%left_operand => canonical(a)
    end if
  end function sqrt_array
!-------------------------------------------------------------------------------
  function get_partial_sqrt(this, upstream_grad) result(output)
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    output = upstream_grad / ( 2._real32 * this )

  end function get_partial_sqrt
!-------------------------------------------------------------------------------
  pure subroutine get_partial_sqrt_val(this, upstream_grad, output)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = upstream_grad * (0.5_real32 / this%val)

  end subroutine get_partial_sqrt_val
!###############################################################################


!###############################################################################
  module function sign_array(scalar, array) result(c)
    !! Add a scalar sign to an autodiff array
    real(real32), intent(in) :: scalar
    class(array_type), intent(in), target :: array
    real(real32), dimension(:,:), allocatable :: c
    ! type(array_type), pointer :: c

    allocate(c(size(array%val,1), size(array%val,2)))
    c = sign(scalar, array%val)
    ! allocate(c)
    ! call c%allocate(array_shape=array%shape)
    ! c%val = sign(scalar, array%val)

    ! if(array%requires_grad) then
    !    c%requires_grad = .true.
    !    call set_operation(c, 'sign')
    !    c%left_operand => canonical(array)
    ! end if
  end function sign_array
!###############################################################################


!###############################################################################
  module function sigmoid_array(a) result(c)
    !! Sigmoid function for autodiff arrays
    implicit none
    class(array_type), intent(in), target :: a
    type(array_type), pointer :: c

    c => a%create_result()
    c%val = 1.0_real32 / (1.0_real32 + exp(-a%val))

    c%get_partial_left => get_partial_sigmoid
    c%get_partial_left_val => get_partial_sigmoid_val
    if(a%requires_grad) then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'sigmoid')
       c%left_operand => canonical(a)
    end if
  end function sigmoid_array
!-------------------------------------------------------------------------------
  function get_partial_sigmoid(this, upstream_grad) result(output)
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    logical :: this_is_temporary_local
    type(array_type), pointer :: ptr

    this_is_temporary_local = this%is_temporary
    this%is_temporary = .false.
    ptr => 1._real32 - this
    ptr => upstream_grad * this * ptr
    this%is_temporary = this_is_temporary_local
    output = ptr
  end function get_partial_sigmoid
!-------------------------------------------------------------------------------
  pure subroutine get_partial_sigmoid_val(this, upstream_grad, output)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = upstream_grad * this%val * (1.0_real32 - this%val)
  end subroutine get_partial_sigmoid_val
!###############################################################################


!###############################################################################
  module function gaussian_array(a, mu, sigma) result(c)
    !! Generate a Gaussian random autodiff array
    implicit none
    class(array_type), intent(in), target :: a
    real(real32), intent(in) :: mu, sigma
    type(array_type), pointer :: c
    type(array_type), pointer :: b_array

    c => a%create_result()
    c%val = 1._real32 / (sqrt(2._real32*pi)*sigma) * &
         exp( -0.5_real32 * ((a%val - mu)/sigma)**2._real32 )

    c%get_partial_left => get_partial_gaussian
    c%get_partial_left_val => get_partial_gaussian_val
    if(a%requires_grad) then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'gaussian')
       c%left_operand => canonical(a)
    end if
    allocate(b_array)
    call b_array%allocate(array_shape=[2, 1], sample_dependent=.false.)
    b_array%requires_grad = .false.
    b_array%val(1,1) = mu
    b_array%val(2,1) = sigma
    c%right_operand => canonical(b_array)

  end function gaussian_array
!-------------------------------------------------------------------------------
  function get_partial_gaussian(this, upstream_grad) result(output)
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    logical :: this_is_temporary_local
    real(real32) :: coeff
    type(array_type), pointer :: ptr1, ptr2, ptr3

    this_is_temporary_local = this%is_temporary
    this%is_temporary = .false.
    coeff = - 1._real32 / ( sqrt(2._real32 * pi ) * this%right_operand%val(2,1)**3 )

    ptr1 => this%left_operand - this%right_operand%val(1,1)
    ptr2 => -0.5_real32 * ( ptr1 / this%right_operand%val(2,1) ) ** 2
    ptr1%is_temporary = .false.
    ptr3 => upstream_grad * coeff * ptr1 * exp(ptr2)
    ptr1%is_temporary = .true.
    this%is_temporary = this_is_temporary_local
    call output%assign_and_deallocate_source(ptr3)
  end function get_partial_gaussian
!-------------------------------------------------------------------------------
  pure subroutine get_partial_gaussian_val(this, upstream_grad, output)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = -upstream_grad * this%val * &
         this%left_operand%val / ( this%right_operand%val(2,1)**2._real32 )

    !(this%val - this%right_operand%val(1,1)) * &
    !     exp( -0.5_real32 * ( &
    !          (this%val - this%right_operand%val(1,1)) / &
    !          this%right_operand%val(2,1) &
    !     )**2 )
  end subroutine get_partial_gaussian_val
!###############################################################################


!###############################################################################
  module function log10_array(a) result(c)
    !! Natural logarithm function for autodiff arrays
    implicit none
    class(array_type), intent(in), target :: a
    type(array_type), pointer :: c

    c => a%create_result()
    c%val = log10(a%val)

    c%get_partial_left => get_partial_log10
    c%get_partial_left_val => get_partial_log10_val
    if(a%requires_grad)then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'log10')
       c%left_operand => canonical(a)
    end if
  end function log10_array
!-------------------------------------------------------------------------------
  function get_partial_log10(this, upstream_grad) result(output)
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    logical :: left_is_temporary_local
    type(array_type), pointer :: ptr

    left_is_temporary_local = this%left_operand%is_temporary
    this%left_operand%is_temporary = .false.
    ptr => upstream_grad * inv_log10 / this%left_operand
    this%left_operand%is_temporary = left_is_temporary_local
    output = ptr
  end function get_partial_log10
!-------------------------------------------------------------------------------
  pure subroutine get_partial_log10_val(this, upstream_grad, output)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = upstream_grad * inv_log10 / this%left_operand%val
  end subroutine get_partial_log10_val
!###############################################################################


!###############################################################################
  module function squared_array(a) result(c)
    !! Square function for autodiff arrays (a*a)
    implicit none
    class(array_type), intent(in), target :: a
    type(array_type), pointer :: c

    type(array_type), pointer :: na, nc

    integer :: i, s

    na => canonical(a)
    c => a%create_result()
    nc => c
    do s = 1, size(na%store, 2)
       !$omp simd
       do i = 1, size(na%store, 1)
          nc%store(i,s) = na%store(i,s) * na%store(i,s)
       end do
    end do

    c%get_partial_left => get_partial_squared
    c%get_partial_left_val => get_partial_squared_val
    c%get_partial_left_val_sum => get_partial_squared_val_sum
    if(a%requires_grad)then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'squared')
       c%left_operand => canonical(a)
    end if
  end function squared_array
!-------------------------------------------------------------------------------
  function get_partial_squared(this, upstream_grad) result(output)
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    logical :: left_is_temporary_local
    type(array_type), pointer :: ptr

    left_is_temporary_local = this%left_operand%is_temporary
    this%left_operand%is_temporary = .false.
    ptr => upstream_grad * this%left_operand * 2._real32
    this%left_operand%is_temporary = left_is_temporary_local
    output = ptr
  end function get_partial_squared
!-------------------------------------------------------------------------------
  subroutine get_partial_squared_val(this, upstream_grad, output)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: i, s, n, ns, nth
    n = size(output, 1)
    ns = size(output, 2)
    nth = kernel_team(this, n, ns)
    !$omp parallel do if(nth > 1) num_threads(nth) schedule(static)
    do s = 1, ns
       !$omp simd
       do i = 1, n
          output(i,s) = upstream_grad(i,s) * this%left_operand%val(i,s) * 2._real32
       end do
    end do
  end subroutine get_partial_squared_val
!-------------------------------------------------------------------------------
  subroutine get_partial_squared_val_sum(this, upstream_grad, output)
    !! Fused partial+sum for squared: output(:,1) = sum_s(upstream * left_op * 2)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, s, ib, iend, n, ns, nth

    n = size(output)
    ns = size(upstream_grad, 2)
    nth = kernel_team(this, n, ns)
    if(.not.this%left_operand%is_sample_dependent)then
       call reduce_samples(output, upstream_grad, n, ns, nth)
       output(:) = output(:) * this%left_operand%val(:,1) * 2._real32
    else if(nth > 1) then
       output(:) = upstream_grad(:,1) * this%left_operand%val(:,1) * 2._real32
       !$omp parallel do if(nth > 1) num_threads(nth) schedule(static)
       do ib = 1, n, 128
          iend = min(n, ib + 127)
          do s = 2, ns
             !$omp simd
             do i = ib, iend
                output(i) = output(i) + &
                     upstream_grad(i,s) * this%left_operand%val(i,s) * 2._real32
             end do
          end do
       end do
    else
       output(:) = upstream_grad(:,1) * this%left_operand%val(:,1) * 2._real32
       do s = 2, ns
          output(:) = output(:) + &
               upstream_grad(:,s) * this%left_operand%val(:,s) * 2._real32
       end do
    end if
  end subroutine get_partial_squared_val_sum
!###############################################################################


!###############################################################################
  module function cubed_array(a) result(c)
    !! Cube function for autodiff arrays (a*a*a)
    implicit none
    class(array_type), intent(in), target :: a
    type(array_type), pointer :: c

    c => a%create_result()
    c%val = a%val * a%val * a%val

    c%get_partial_left => get_partial_cubed
    c%get_partial_left_val => get_partial_cubed_val
    if(a%requires_grad)then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'cubed')
       c%left_operand => canonical(a)
    end if
  end function cubed_array
!-------------------------------------------------------------------------------
  function get_partial_cubed(this, upstream_grad) result(output)
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    logical :: left_is_temporary_local
    type(array_type), pointer :: ptr

    left_is_temporary_local = this%left_operand%is_temporary
    this%left_operand%is_temporary = .false.
    ptr => upstream_grad * this%left_operand * this%left_operand * 3._real32
    this%left_operand%is_temporary = left_is_temporary_local
    output = ptr
  end function get_partial_cubed
!-------------------------------------------------------------------------------
  pure subroutine get_partial_cubed_val(this, upstream_grad, output)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = upstream_grad * this%left_operand%val * this%left_operand%val * 3._real32
  end subroutine get_partial_cubed_val
!###############################################################################



end submodule diffstruc__operations_maths_sub
