#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <stdlib.h>
#  include <sys/mman.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* A mapping is a new object: zero without a file, and of any contents with one.
 * Sharing it with a file or another process is not modelled. */
void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
__ESBMC_HIDE:;
  if (!length)
  {
    errno = EINVAL;
    return MAP_FAILED;
  }
  void *p = flags & MAP_ANONYMOUS ? calloc(1, length) : malloc(length);
  if (!p || nondet_bool())
  {
    free(p);
    __ESBMC_fail_errno();
    return MAP_FAILED;
  }
  return p;
}

/* Unmapping a part of a mapping leaves all of it accessible. */
int munmap(void *addr, size_t length)
{
__ESBMC_HIDE:;
  if (!length)
  {
    errno = EINVAL;
    return -1;
  }
  if (
    __ESBMC_is_dynamic[__ESBMC_POINTER_OBJECT(addr)] &&
    __ESBMC_POINTER_OFFSET(addr) == 0 &&
    length >= __builtin_object_size(addr, 0))
    free(addr);
  return 0;
}

static int __esbmc_mapping_call(void)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return 0;
  __ESBMC_fail_errno();
  return -1;
}

int mprotect(void *addr, size_t length, int prot)
{
__ESBMC_HIDE:;
  return __esbmc_mapping_call();
}

int msync(void *addr, size_t length, int flags)
{
__ESBMC_HIDE:;
  return __esbmc_mapping_call();
}
#endif
