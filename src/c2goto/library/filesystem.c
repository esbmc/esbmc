#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <sys/stat.h>
#  include <unistd.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* The files themselves are not modelled, so each call may fail or succeed. */
static int __esbmc_zero_or_error(void)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return 0;
  __ESBMC_fail_errno();
  return -1;
}

int access(const char *path, int mode)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int chdir(const char *path)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int chmod(const char *path, mode_t mode)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int chown(const char *path, uid_t owner, gid_t group)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int fchdir(int fd)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int fchmod(int fd, mode_t mode)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int fchown(int fd, uid_t owner, gid_t group)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int fsync(int fd)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int ftruncate(int fd, off_t length)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int link(const char *path, const char *name)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int lockf(int fd, int command, off_t size)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int mkdir(const char *path, mode_t mode)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int mkfifo(const char *path, mode_t mode)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int rmdir(const char *path)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int symlink(const char *path, const char *name)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int truncate(const char *path, off_t length)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int unlink(const char *path)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}
#endif
