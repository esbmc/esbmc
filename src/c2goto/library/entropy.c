#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <stdint.h>
#  include <sys/types.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);
void __VERIFIER_nondet_memory(void *mem, size_t size);

int getentropy(void *buf, size_t size)
{
__ESBMC_HIDE:;
  if (size > 256 || nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  __VERIFIER_nondet_memory(buf, size);
  return 0;
}

/* Can return fewer bytes than SIZE. What follows them holds any bytes too. */
ssize_t getrandom(void *buf, size_t size, unsigned int flags)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  size_t written = nondet_ulong();
  __ESBMC_assume(written <= size && written <= PTRDIFF_MAX);
  __ESBMC_assume(written || !size);
  __VERIFIER_nondet_memory(buf, size);
  return (ssize_t)written;
}

uint32_t arc4random(void)
{
__ESBMC_HIDE:;
  return nondet_uint();
}

uint32_t arc4random_uniform(uint32_t bound)
{
__ESBMC_HIDE:;
  uint32_t value = nondet_uint();
  __ESBMC_assume(value < bound || (!value && !bound));
  return value;
}

void arc4random_buf(void *buf, size_t size)
{
__ESBMC_HIDE:;
  __VERIFIER_nondet_memory(buf, size);
}
#endif
