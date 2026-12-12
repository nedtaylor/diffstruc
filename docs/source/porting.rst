Porting from the owning implementation
======================================

Earlier releases of ``array_type`` owned their value storage, gradients and
operands, and had to be cleaned up by hand.
Now ``array_type`` is a lightweight handle into a context that owns all of that
memory. Maths code is unchanged; what changes is the lifetime of results and a
few data members.

This page is the migration checklist. It is split into user-facing changes and
backend changes for custom operations. The complete memory model is described
in :doc:`tutorials/memory_management`.


User API
--------

This section is for code that only calls diffstruc operations.

Summary
~~~~~~~

.. list-table::
   :header-rows: 1

   * - Still valid
     - No longer valid
   * - ``use diffstruc``, ``type(array_type)``, all operators
     - ``deallocate(handle)`` on a pointer result
   * - ``x%allocate(...)``, ``x%val`` read/write, ``x%grad%val``
     - ``allocated(x%val)`` / ``deallocate(x%val)`` (``%val`` is a view)
   * - ``grad_forward``, ``grad_reverse()``, ``set_direction``
     - ``grad_reverse(reset_graph=...)``; call ``grad_reverse()`` instead
   * - ``nullify_graph()``, ``%deallocate()``
     - setting ``is_temporary`` / ``is_sample_dependent`` before ``allocate``
   * - ``sum``, ``mean``, ``exp``, ``log``, trig, ``matmul``, ...
     - deep-copy semantics of assignment into an unbound handle

Lifetime and cleanup
~~~~~~~~~~~~~~~~~~~~

The context owns every record, value buffer and gradient.
A pointer result is a view of a context-owned record, so it must never be passed
to Fortran's ``deallocate``:

.. code-block:: fortran

   f => x**2 + x
   call f%grad_reverse()
   print *, x%grad%val(:, 1)

   call f%nullify_graph()   ! releases the expression and its operands
   ! deallocate(f)          ! WRONG: aborts, the record is context-owned

``call f%deallocate()`` still exists.
It gives *that node's* storage back to the context and unbinds the handle;
calling it after ``nullify_graph`` is a harmless no-op.
To release everything a context owns, use ``reset_default_context()`` for the
default context or ``reset_context(ctx)`` for a named one.
``checkpoint_context(ctx)`` and ``rollback_context(ctx)`` release only the
region created after the checkpoint and are useful for bounded scratch work.

``nullify_graph`` keeps root variables: nodes marked ``requires_grad`` that
have no operands. That is why ``x`` above is still usable afterwards. Nodes
that are not roots are released, and any handle that still refers to them is
rejected as stale instead of being dereferenced.

Assignment
~~~~~~~~~~

Assignment to an **unbound** handle binds the handle to the source's record.
Nothing is copied, so both handles view the same values:

.. code-block:: fortran

   type(array_type) :: saved
   saved = x              ! shares x's record
   saved%val(1, 1) = 99   ! x%val(1, 1) is now 99

To copy values, bind the target first.
Assignment into an already-bound handle copies into its existing record:

.. code-block:: fortran

   call copy%allocate(array_shape=shape(x))   ! bind the target
   copy = x                                   ! value copy
   copy%val(1, 1) = 99                        ! x is unchanged

For graph expressions, ``p => expr%duplicate_graph()`` deep-copies the graph
(root variables are shared, so the copy differentiates the same inputs).

Allocation
~~~~~~~~~~

``array_shape`` follows the storage convention: **the last entry is the number
of samples, the leading entries are the logical shape**. ``%val`` is always
rank 2, ``(elements, samples)``, whatever the logical shape is.

.. code-block:: fortran

   call x%allocate(array_shape=[d, batch])       ! rank 1, d elements, batch samples
   call w%allocate(array_shape=[rows, cols, 1])  ! rank 2, one sample

The flags can be set in the same call, which avoids touching them before the
handle is bound:

.. code-block:: fortran

   call w%allocate(array_shape=[rows, cols, 1], &
        sample_dependent=.false., temporary=.false.)

``source=`` accepts a value of the same total size, so a logical matrix can be
passed directly:

.. code-block:: fortran

   call w%allocate(array_shape=[rows, cols, 1], source=matrix)

``set_shape`` is only needed to re-interpret an existing allocation (for
example after allocating a flattened ``[rows*cols, 1]`` view).

.. warning::

   ``is_sample_dependent`` and ``is_temporary`` are views of flags stored in
   the context record. They are unbound until the handle refers to a record,
   so assigning them *before* ``allocate`` is a null-pointer dereference. Set
   them after ``allocate`` (as the tutorials do) or pass the keyword arguments
   shown above.

Reverse mode and gradients
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``reset_graph=`` argument has been removed from ``grad_reverse()``. Replace
calls that passed it:

.. code-block:: fortran

   ! Before
   call f%grad_reverse(reset_graph=.true.)

   ! After
   call f%grad_reverse()

The separate ``reset_graph()`` method still exists when you explicitly want to
clear or release the gradient side of a graph. ``grad_reverse()`` does not need
it: the per-pass tag makes the first contribution to each accumulator overwrite
stale contents.

If you used ``reset_graph=.false.`` to accumulate gradients across calls,
accumulate explicitly now. Repeated ``grad_reverse()`` calls overwrite the
gradients of variables reached by the new pass rather than adding to them.

Gradients are still read as ``x%grad%val``. Their layout follows the variable:
a rank-1 variable of ``d`` elements with ``n`` samples keeps a ``(d, n)``
gradient, and a ``rows x cols`` variable with one sample keeps a
``(rows, cols)`` gradient.

Calling code
~~~~~~~~~~~~

* Operators, functions, reductions, ``matmul`` and forward mode keep their
  signatures; results are still ``type(array_type), pointer``. Reverse mode now
  takes no arguments: see `Reverse mode and gradients`_ for the removed
  ``reset_graph=`` argument.
* ``%val`` is a pointer view: use ``associated(x%val)`` rather than
  ``allocated(x%val)``, and never deallocate it.
* ``nullify_graph()`` no longer accepts the ``ignore_ownership`` argument.
* Helpers that replacement code may find useful: ``context_of``, ``canonical``,
  ``live``, ``default_context``, ``reset_default_context``, ``set_shape``, and
  the ``tanhf`` operation (approximate, see the README).

Verification
~~~~~~~~~~~~

``test/test_porting.f90`` exercises the user-facing items above (keyword
allocation, matrix ``source=``, ``set_shape`` rank, sharing versus copying and
cleanup order).


Backend: custom operations
--------------------------

This section is for code that defines custom autodiff operations.

Summary
~~~~~~~

.. list-table::
   :header-rows: 1

   * - Still valid
     - No longer valid
   * - ``create_result``, ``get_partial_left``/``get_partial_right``,
       ``assign_and_deallocate_source``
     - ``owns_left_operand``, ``owns_right_operand``, ``owns_gradient``,
       ``fix_pointer``
   * - ``set_operation`` and the operation name/opcode fields
     - reference counting or manual operand cleanup

Custom-operation example
~~~~~~~~~~~~~~~~~~~~~~~~

The shape of a custom operation is unchanged; only the ownership bookkeeping is
removed:

.. code-block:: fortran

   function my_op(a) result(c)
     class(array_type), intent(in), target :: a
     type(array_type), pointer :: c

     c => a%create_result()          ! same shape as a, context-owned
     c%val = cos(a%val)              ! your operation

     c%get_partial_left => my_op_partial
     c%get_partial_left_val => my_op_partial_val
     c%value_partial_ok = .true.     ! opt in to the value partial
     if(a%requires_grad) then
       c%requires_grad = .true.
       c%is_forward = a%is_forward
       call set_operation(c, 'my_op')
       c%left_operand => a
       ! c%owns_left_operand = ...  <- removed; delete this line
     end if
   end function my_op

The graph partial must keep the documented signature and finish with
``output%assign_and_deallocate_source(ptr)``.

Operation names and dispatch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The engine stores both the operation name (``c%operation``) and an integer
opcode (``c%operation_id``). Reverse mode dispatches on the opcode, not on the
character name.

Custom operations must use a name that is not a built-in operation name.
``call set_operation(c, 'my_op')`` sets the name and matching opcode
consistently; an unknown name maps to ``op_other``. Direct assignment with
``c%operation = 'my_op'`` is acceptable for the name but leaves the opcode at
``op_none``. Either way, reverse mode uses the graph partial for a custom
operation unless the node opts in to the value partial with
``value_partial_ok = .true.``.

Value partials
~~~~~~~~~~~~~~

``get_partial_left_val`` / ``get_partial_right_val`` (and the sum-reduced
variants) are optional for custom operations. The engine trusts them for the
built-in operations automatically; for a custom node it uses them only when the
node sets ``value_partial_ok = .true.``. Without that opt-in, reverse mode uses
the graph partial, which is always correct but slower.

The ``upstream_grad`` dummy argument of these value partials is now declared
``contiguous``::

    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad

The engine guarantees that every upstream buffer it passes is contiguous, so
the attribute lets a partial rely on that guarantee (for example to vectorise
more aggressively or to call BLAS directly). This is a breaking change to the
procedure-pointer interface: a custom operation whose value partial omits
``contiguous`` will no longer match it, so add the attribute to every
``get_partial_left_val`` / ``get_partial_right_val`` and ``_val_sum`` variant.

Ownership and lifetime rules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Delete ``owns_left_operand`` / ``owns_right_operand`` / ``owns_gradient`` /
  ``fix_pointer``. The context releases operands; nothing is reference counted.
* Do not keep a pointer to ``c%val`` beyond the life of the graph. Use
  ``c%extract(values)`` or assign to a Fortran array to keep the numbers.
* ``nullify_graph()`` no longer accepts the ``ignore_ownership`` argument.

Verification
~~~~~~~~~~~~

``test/test_porting.f90`` also exercises a custom operation with a graph
partial and checks the reverse-mode gradient.
