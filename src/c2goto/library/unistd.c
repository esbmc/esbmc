#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <limits.h>
#  include <stdlib.h>
#  include <unistd.h>

void __VERIFIER_nondet_memory(void *mem, size_t size);
// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* Writes any string that fits in SIZE bytes, with its null character, and
 * returns its length. */
static size_t __esbmc_any_string(char *buf, size_t size)
{
__ESBMC_HIDE:;
  size_t len = nondet_ulong();
  __ESBMC_assume(len < size);
  __VERIFIER_nondet_memory(buf, len + 1);
  buf[len] = 0;
  return len;
}

/* With a null BUF, POSIX leaves the result open; glibc and macOS allocate. */
char *getcwd(char *buf, size_t size)
{
__ESBMC_HIDE:;
  if (nondet_bool() || (buf && !size))
  {
    __ESBMC_fail_errno();
    return NULL;
  }
  if (buf)
  {
    __esbmc_any_string(buf, size);
    return buf;
  }
  if (!size)
    size = 4096;
  buf = malloc(size);
  if (!buf)
    return NULL;
  // A new object holds any bytes, so a loop that writes them is not needed.
  size_t len = nondet_ulong();
  __ESBMC_assume(len < size);
  buf[len] = 0;
  return buf;
}

int gethostname(char *name, size_t len)
{
__ESBMC_HIDE:;
  if (!len || nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  __esbmc_any_string(name, len);
  return 0;
}

/* Does not write a null character. */
ssize_t readlink(const char *path, char *buf, size_t size)
{
__ESBMC_HIDE:;
  if (!size || nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  size_t len = nondet_ulong();
  __ESBMC_assume(len >= 1 && len <= size && len <= SSIZE_MAX);
  __VERIFIER_nondet_memory(buf, len);
  return (ssize_t)len;
}
#endif
