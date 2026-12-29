#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <sys/utsname.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* Any null-terminated strings. */
int uname(struct utsname *name)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct utsname any;
  any.sysname[sizeof any.sysname - 1] = 0;
  any.nodename[sizeof any.nodename - 1] = 0;
  any.release[sizeof any.release - 1] = 0;
  any.version[sizeof any.version - 1] = 0;
  any.machine[sizeof any.machine - 1] = 0;
  *name = any;
  return 0;
}
#endif
