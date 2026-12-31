#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <stdlib.h>
#  include <string.h>
#  include <sys/mman.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);
void __VERIFIER_nondet_memory(void *mem, size_t size);

void __ESBMC_unsupported(const char *construct);

// Shared with fork (process.c).
extern _Bool __esbmc_has_shared_mapping;
extern _Bool __esbmc_has_forked;

/* Whether LENGTH bytes at ADDR are a part of one mapping. */
static _Bool __esbmc_is_mapped(void *addr, size_t length)
{
__ESBMC_HIDE:;
  return __ESBMC_is_dynamic[__ESBMC_POINTER_OBJECT(addr)] &&
         __ESBMC_alloc[__ESBMC_POINTER_OBJECT(addr)] &&
         length <= __builtin_object_size(addr, 0);
}

/* A mapping is a new object: zero without a file, and of any contents with one.
 * Sharing it with a file is not modelled, and sharing it with another process
 * is unsupported. With MAP_FIXED, it replaces a part of the mapping at ADDR; an
 * address outside of all mappings is not kept. */
void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
__ESBMC_HIDE:;
  if (!length)
  {
    errno = EINVAL;
    return MAP_FAILED;
  }
  if (flags & MAP_SHARED)
  {
    __ESBMC_atomic_begin();
    _Bool has_forked = __esbmc_has_forked;
    __esbmc_has_shared_mapping = 1;
    __ESBMC_atomic_end();
    if (has_forked && !(flags & MAP_ANONYMOUS))
      __ESBMC_unsupported("mmap of a file with MAP_SHARED after fork");
  }
  if (flags & MAP_FIXED && __esbmc_is_mapped(addr, length))
  {
    if (nondet_bool())
    {
      __ESBMC_fail_errno();
      return MAP_FAILED;
    }
    if (flags & MAP_ANONYMOUS)
      memset(addr, 0, length);
    else
      __VERIFIER_nondet_memory(addr, length);
    return addr;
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
