#ifndef DIFFSTRUC_TEST_IFX_COMPAT_H
#define DIFFSTRUC_TEST_IFX_COMPAT_H
#ifdef __INTEL_LLVM_COMPILER
#define IFX_TEST_SAVE , save
#else
#define IFX_TEST_SAVE
#endif
#endif

! IFX 2026.2 workarounds used by the tests:
! - IFX_TEST_SAVE adds SAVE to local scalar array_type handles.
! - Local allocatable arrays of array_type are replaced by allocated pointer
!   arrays under IFX to avoid the same compiler ICE.
