.. _faq:

==========================
Frequently Asked Questions
==========================


Stack-size errors at runtime
----------------------------

Symptoms include an abort with ``stopping due to failed executions``,
a segmentation fault, or a stack-overflow error, especially with large
arrays under flang or ifx.

This usually comes from large automatic array temporaries using the
process stack. It is not the same as an internal compiler error (ICE).

Workarounds:

.. code-block:: bash

   ulimit -s unlimited

If the system rejects ``unlimited``, use a large finite limit:

.. code-block:: bash

   ulimit -s 65536

The limit applies to the current shell/container only. Prefer heap or
pointer workspaces for large temporaries where possible; the current
non-BLAS matmul paths use explicit workspace rather than large automatic
arrays.

A crash in the compiler itself (for example ``xfortcom`` with
``error #10106``) is a compiler bug, not a stack-size problem.
Increasing ``ulimit`` does not fix those; see the reproducers under
``reproducers/`` and report them to Intel.


Why are flang/ifx builds slower than gfortran?
----------------------------------------------

Check the actual optimisation flags first. In the tested FPM 0.13 setup,
the release profile passed ``-O3 -funroll-loops`` to gfortran but no
``-O`` flag to flang or ifx. Flang therefore built at ``-O0``, and ifx
used its default ``-O2``.

Pass explicit flags for benchmarking/release builds:

.. code-block:: bash

   fpm build --profile release --compiler flang --flag "-O3"
   fpm build --profile release --compiler ifx   --flag "-O3 -xHost"

On native x86-64, CPU-specific flags such as ``-march=native`` or
``-xHost`` can help; do not draw conclusions from emulated containers.

Two further differences:

* The intrinsic ``tanh`` is slow under flang and, to a lesser extent, ifx.
  The separate ``tanhf`` operation uses a Padé approximation and is much
  faster; use it when its accuracy is acceptable.
* Matrix multiplication is dominated by the BLAS library. Link an
  optimised BLAS (for example OpenBLAS or MKL) rather than netlib
  reference BLAS when benchmarking.

See :doc:`parallelism` and :doc:`porting` for the current build and
migration details.
