#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <sys/statvfs.h>
#  ifdef __linux__
#    include <sys/vfs.h>
#  else
#    include <sys/param.h>
#    include <sys/mount.h>
#  endif

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* The state of the file system is not modelled. The members are not limited:
 * their types depend on the system and on macros such as _FILE_OFFSET_BITS, so
 * the program's struct can differ. */
int statvfs(const char *__restrict path, struct statvfs *__restrict buf)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct statvfs any;
  *buf = any;
  return 0;
}

int fstatvfs(int fd, struct statvfs *buf)
{
__ESBMC_HIDE:;
  return statvfs("", buf);
}

int statfs(const char *path, struct statfs *buf)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct statfs any;
  *buf = any;
  return 0;
}

int fstatfs(int fd, struct statfs *buf)
{
__ESBMC_HIDE:;
  return statfs("", buf);
}
#endif
