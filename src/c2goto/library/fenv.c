#include <fenv.h>

int __ESBMC_rounding_mode = 0;

inline int fegetround(void)
{
__ESBMC_HIDE:;
  return __ESBMC_rounding_mode == 3   ? FE_DOWNWARD
         : __ESBMC_rounding_mode == 0 ? FE_TONEAREST
         : __ESBMC_rounding_mode == 4 ? FE_TOWARDZERO
         : __ESBMC_rounding_mode == 2 ? FE_UPWARD
                                      : -1;
}

/* A natively compiled program uses the host's FE_* macros, but a goto binary
 * produced on another architecture carries that platform's values: x86 encodes
 * the mode in bits 10-11 (FE_DOWNWARD 0x400, FE_UPWARD 0x800, FE_TOWARDZERO
 * 0xc00) and AArch64 in bits 22-23 with UPWARD and DOWNWARD swapped
 * (FE_UPWARD 0x400000, FE_DOWNWARD 0x800000, FE_TOWARDZERO 0xc00000). The two
 * encodings are disjoint, so recognising both is unambiguous. Without it an
 * unrecognised value fell through to the to-nearest default and --binary
 * verification of a foreign binary silently ignored every fesetround. */
#define __ESBMC_FE_X86_DOWNWARD 0x400
#define __ESBMC_FE_X86_UPWARD 0x800
#define __ESBMC_FE_X86_TOWARDZERO 0xc00
#define __ESBMC_FE_ARM_UPWARD 0x400000
#define __ESBMC_FE_ARM_DOWNWARD 0x800000
#define __ESBMC_FE_ARM_TOWARDZERO 0xc00000

inline int fesetround(int rounding_mode)
{
__ESBMC_HIDE:;
  if (
    rounding_mode == FE_DOWNWARD || rounding_mode == __ESBMC_FE_X86_DOWNWARD ||
    rounding_mode == __ESBMC_FE_ARM_DOWNWARD)
    __ESBMC_rounding_mode = 3;
  else if (rounding_mode == FE_TONEAREST)
    __ESBMC_rounding_mode = 0;
  else if (
    rounding_mode == FE_TOWARDZERO ||
    rounding_mode == __ESBMC_FE_X86_TOWARDZERO ||
    rounding_mode == __ESBMC_FE_ARM_TOWARDZERO)
    __ESBMC_rounding_mode = 4;
  else if (
    rounding_mode == FE_UPWARD || rounding_mode == __ESBMC_FE_X86_UPWARD ||
    rounding_mode == __ESBMC_FE_ARM_UPWARD)
    __ESBMC_rounding_mode = 2;
  else
    return 1; // C11 7.6.3.2p2: an unrecognised mode is not applied
  return 0;
}

/* Arithmetic does not record exceptions, so any flag may be set, and those that
 * the program raised itself are. A flag is unknown again once it is cleared. */
static int __ESBMC_fe_raised = 0;

#undef feclearexcept
#undef fegetexceptflag
#undef feraiseexcept
#undef fesetexceptflag
#undef fetestexcept
#undef fegetenv
#undef feholdexcept
#undef fesetenv
#undef feupdateenv

int feclearexcept(int excepts)
{
__ESBMC_HIDE:;
  __ESBMC_fe_raised &= ~excepts;
  return 0;
}

int fetestexcept(int excepts)
{
__ESBMC_HIDE:;
  return (nondet_int() | __ESBMC_fe_raised) & excepts;
}

int fegetexceptflag(fexcept_t *flagp, int excepts)
{
__ESBMC_HIDE:;
  fexcept_t flags;
  *flagp = flags;
  return 0;
}

int fesetexceptflag(const fexcept_t *flagp, int excepts)
{
__ESBMC_HIDE:;
  __ESBMC_fe_raised &= ~excepts;
  return 0;
}

/* The start of a fenv_t keeps the rounding mode; its members differ between
 * systems. */
int fegetenv(fenv_t *envp)
{
__ESBMC_HIDE:;
  *(int *)envp = __ESBMC_rounding_mode;
  return 0;
}

int feholdexcept(fenv_t *envp)
{
__ESBMC_HIDE:;
  __ESBMC_fe_raised = 0;
  return fegetenv(envp);
}

int fesetenv(const fenv_t *envp)
{
__ESBMC_HIDE:;
  __ESBMC_fe_raised = 0;
  // C11 7.6p10: the default environment rounds to nearest.
  __ESBMC_rounding_mode = envp == FE_DFL_ENV ? 0 : *(const int *)envp;
  return 0;
}

// The C library of Windows defines these two in <fenv.h>.
#ifndef _WIN32
int feraiseexcept(int excepts)
{
__ESBMC_HIDE:;
  __ESBMC_fe_raised |= excepts;
  return 0;
}

int feupdateenv(const fenv_t *envp)
{
__ESBMC_HIDE:;
  int raised = __ESBMC_fe_raised;
  fesetenv(envp);
  // C11 7.6.4.4p2: the exceptions raised before stay raised.
  __ESBMC_fe_raised = raised;
  return 0;
}
#endif
