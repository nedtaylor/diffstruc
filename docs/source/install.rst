Installation
============

This guide will help you install and set up the **diffstruc** library for automatic differentiation in Fortran.


Getting the Source Code
-----------------------

The diffstruc library can be obtained from the GitHub repository:

.. code-block:: bash

   git clone https://github.com/nedtaylor/diffstruc.git
   cd diffstruc

It is planned to add diffstruc to the Fortran Package Manager (fpm) registry in the future for easier installation.
Until then, please follow the instructions below to build and install the library manually.

Prerequisites
-------------

Required Dependencies
~~~~~~~~~~~~~~~~~~~~~

To build and use diffstruc, you need:

1. **A Fortran Compiler** (compatible with Fortran 2018 or later)
2. A Fortran build system; we recommend using:

   a. **Fortran Package Manager (fpm)** - https://github.com/fortran-lang/fpm
   b. Alt. **CMake** - https://cmake.org

3. **coreutils** - (dependency handled automatically by fpm) https://github.com/nedtaylor/coreutils

.. note::
   Use a current compiler release; the tested versions are listed under
   `Supported Compilers`_ below.

fpm is the recommended build system for diffstruc due to its simplicity and ease of use with Fortran projects.

coreutils is a lightweight Fortran library that provides essential precision types, mathematical constants, and utility functions.
The installation of coreutils is managed automatically by fpm when building diffstruc.

Supported Compilers
~~~~~~~~~~~~~~~~~~~

The library has been developed and tested with:

* **gfortran** -- 14.3.0, 15.2.0, 16.2.0
* **ifx** -- Intel Fortran Compiler 2025.2.0, 2025.3.0
* **flang** -- Flang 22.1.1, 23.1.7

Installing Dependencies
-----------------------

Installing fpm
~~~~~~~~~~~~~~

**Linux/macOS:**

You can install fpm using one of the following methods:

.. code-block:: bash

   # Using conda
   conda install -c conda-forge fpm

   # Or download pre-built binary from GitHub releases
   # https://github.com/fortran-lang/fpm/releases

**Manual Installation:**

.. code-block:: bash

   git clone https://github.com/fortran-lang/fpm
   cd fpm
   ./install.sh

See the `fpm documentation <https://fpm.fortran-lang.org/install/index.html>`_ for detailed installation instructions.

Installing a Fortran Compiler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Ubuntu/Debian:**

.. code-block:: bash

   # For GCC/gfortran (use a current release)
   sudo apt-get update
   sudo apt-get install gfortran

**macOS:**

.. code-block:: bash

   # Using Homebrew
   brew install gcc

   # This typically installs as gfortran-<version>
   # Check your version
   gfortran --version

**Intel Fortran (ifx):**

Download from the `Intel oneAPI website <https://www.intel.com/content/www/us/en/developer/tools/oneapi/fortran-compiler.html>`_.

Installing coreutils
~~~~~~~~~~~~~~~~~~~~

coreutils will be installed automatically by fpm or CMake when you build diffstruc, so no manual installation is necessary.

Installing the library
~~~~~~~~~~~~~~~~~~~~~~

Using diffstruc as an fpm dependency (shown below) needs no installation step.
If you prefer a prefix install, the package manifest declares the library, so

.. code-block:: bash

   fpm install --profile release --prefix "$HOME/.local"

installs ``libdiffstruc.a`` and the ``.mod`` files under ``lib/`` and
``include/``.

Building diffstruc with fpm
---------------------------

Once you have installed the prerequisites, building diffstruc is straightforward using fpm.

Basic Build
~~~~~~~~~~~

In the repository main directory, run:

.. code-block:: bash

   fpm build --profile release

This will compile the library with optimization flags for production use.

To build the approximate hyperbolic tangent kernel (``tanhf`` in place of
``tanh``, about ten times faster with a maximum absolute error of 8.5e-5),
add the preprocessor definition:

.. code-block:: bash

   fpm build --profile release --flag "-DDIFFSTRUC_FAST_TANH"

More on the accuracy trade-off is in the project README.

OpenMP Build
~~~~~~~~~~~~

To enable the optional OpenMP kernels with fpm, pass the compiler flag:

.. code-block:: bash

   fpm build --profile release --flag "-fopenmp"

Development Build
~~~~~~~~~~~~~~~~~

For development and debugging, you can build without the release profile:

.. code-block:: bash

   fpm build

This compiles faster but without optimizations.


Building diffstruc with CMake
-----------------------------

An alternative to fpm is to use CMake for building diffstruc.

In the repository main directory, create a build directory and run CMake:

.. code-block:: bash

   mkdir build
   cd build
   cmake ..
   cmake --build .
   make install

This will compile the library using CMake's default settings.
The library files will be installed to the default local location (usually ``~/.local/``).

To enable the optional OpenMP kernels, configure with:

.. code-block:: bash

   cmake -S . -B build -DUSE_OPENMP=ON


Testing the Installation
------------------------

Testing with fpm
~~~~~~~~~~~~~~~~

To verify that diffstruc has been installed correctly and works as expected, run the test suite:

.. code-block:: bash

   fpm test

This runs a set of test programs (found in the ``test/`` directory) to ensure:

* Core functionality works correctly
* Memory management is functioning properly
* Forward and reverse mode differentiation produce correct results
* Higher-order derivatives are computed accurately

If all tests pass, your installation is successful!

.. note::
   Some tests may take a few minutes to complete, especially memory stress tests with many iterations.

Testing with CMake
~~~~~~~~~~~~~~~~~~

If you built diffstruc using CMake, you can run the tests as follows:

.. code-block:: bash

   cd build
   ctest

This will execute the test suite and report any failures.


Using diffstruc in Your Project
--------------------------------

With fpm
~~~~~~~~

The easiest way to use diffstruc in your own fpm project is to add it as a dependency in your ``fpm.toml``:

.. code-block:: toml

   [dependencies]
   diffstruc = { git = "https://github.com/nedtaylor/diffstruc.git" }

Then in your Fortran code:

.. code-block:: fortran

   program my_program
     use diffstruc
     implicit none

     type(array_type) :: x, y
     type(array_type), pointer :: f

     ! Your code here...
   end program my_program

With CMake
~~~~~~~~~~

If you are using CMake for your Fortran project, you can include diffstruc by adding the following to your ``CMakeLists.txt``:

.. code-block:: cmake

   include(FetchContent)
   FetchContent_Declare(
      diffstruc
      GIT_REPOSITORY https://github.com/nedtaylor/diffstruc.git
      GIT_TAG        development
      FIND_PACKAGE_ARGS NAMES diffstruc
   )
   FetchContent_MakeAvailable(diffstruc)
   find_package(diffstruc REQUIRED)

   add_dependencies(${PROJECT_NAME} diffstruc)
   target_link_libraries(${PROJECT_NAME} diffstruc)

Then in your Fortran code, you can use diffstruc as shown above.

Quick Start Example
--------------------

Here's a simple example to verify your installation:

.. code-block:: fortran

   program test_diffstruc
     use diffstruc
     implicit none

     type(array_type) :: x, y
     type(array_type), pointer :: f, xgrad

     ! Allocate arrays (2x2, one sample) and mark them as variables
     call x%allocate([2,2,1], source=2.0, temporary=.false.)
     call y%allocate([2,2,1], source=10.0, temporary=.false.)

     ! Enable gradient tracking
     call x%set_requires_grad(.true.)

     ! Compute function: f = x * y + sin(x)
     f => x * y + sin(x)
     write(*,*) 'Value of f:', f%val(:,1)

     ! Compute gradient df/dx
     xgrad => f%grad_forward(x)
     write(*,*) 'Gradient of f w.r.t x:', xgrad%val(:,1)

     ! Clean up: the context owns the records, so only the graph is released
     call f%nullify_graph()
     call xgrad%nullify_graph()
   end program test_diffstruc

Save this as ``test.f90`` and compile with:

.. code-block:: bash

   fpm run test


Troubleshooting
---------------

Compiler Version Issues
~~~~~~~~~~~~~~~~~~~~~~~

> **_NOTE:_**
> This issue may be resolved now, as the `array_type` has no finaliser, so the compiler limitation that affected older gfortran versions might no longer apply (not verified).
> The library is tested with the compilers listed above.

If you encounter errors related to ``final`` or ``finalise_array``, this will likely be due to using an outdated Fortran compiler.

**Solution:** Ensure your gfortran version is at least 14.3.0:

.. code-block:: bash

   gfortran --version

If your version is older, upgrade your compiler.

fpm Not Found
~~~~~~~~~~~~~

If you get ``fpm: command not found``:

**Solution:** Ensure fpm is installed and in your PATH:

.. code-block:: bash

   which fpm
   # If not found, install fpm or add its location to PATH
   export PATH="$HOME/.local/bin:$PATH"

Module File Errors
~~~~~~~~~~~~~~~~~~

If you see errors about missing ``.mod`` files:

**Solution:** Clean the build directory and rebuild:

.. code-block:: bash

   rm -rf build/
   fpm build --profile release


Getting Help
------------

If you encounter issues:

1. Check the `GitHub Issues <https://github.com/nedtaylor/diffstruc/issues>`_ page
2. Review the :doc:`api` documentation
3. Open an issue on the GitHub issue tracker, making sure to follow the (:git:`contributing guidelines<CONTRIBUTING.md>`).
