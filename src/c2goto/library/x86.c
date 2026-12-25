/* Operational models of clang's x86 add-with-carry and subtract-with-borrow
 * builtins, which adcintrin.h and adxintrin.h call. The frontend renames
 * __builtin_ia32_* to the __ESBMC_ia32_* models below.
 *
 * Any nonzero carry-in counts as 1. The arithmetic is done in a wider signed
 * type, so the wrap-around these builtins define is not reported by the
 * overflow checks. */

#define __ESBMC_IA32_CARRY(bits, T, W)                                         \
  unsigned char __ESBMC_ia32_addcarryx_u##bits(                                \
    unsigned char carry, T x, T y, T *out)                                     \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    W sum = (W)x + y + (carry != 0);                                           \
    *out = (T)sum;                                                             \
    return sum >> bits;                                                        \
  }                                                                            \
                                                                               \
  unsigned char __ESBMC_ia32_subborrow_u##bits(                                \
    unsigned char borrow, T x, T y, T *out)                                    \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    W diff = (W)x - y - (borrow != 0);                                         \
    *out = (T)diff;                                                            \
    return diff < 0;                                                           \
  }

__ESBMC_IA32_CARRY(32, unsigned int, long long)

/* The 64-bit builtins exist only on x86-64. */
#ifdef __SIZEOF_INT128__
__ESBMC_IA32_CARRY(64, unsigned long long, __int128)
#endif
