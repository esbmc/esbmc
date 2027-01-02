#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <fcntl.h>
#  include <sys/file.h>
#  include <sys/stat.h>
#  include <sys/time.h>
#  include <unistd.h>
#  include <utime.h>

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

int creat(const char *path, mode_t mode)
{
__ESBMC_HIDE:;
  return open(path, O_CREAT | O_WRONLY | O_TRUNC, mode);
}

int openat(int directory, const char *path, int flags, ...)
{
__ESBMC_HIDE:;
  return open(path, flags);
}

int flock(int fd, int operation)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int lchown(const char *path, uid_t owner, gid_t group)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int mknod(const char *path, mode_t mode, dev_t device)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int utime(const char *path, const struct utimbuf *times)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int utimes(const char *path, const struct timeval *times)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int futimens(int fd, const struct timespec *times)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error();
}

int isatty(int fd)
{
__ESBMC_HIDE:;
  return __esbmc_zero_or_error() + 1;
}

/* The mask that this process inherits is not known. */
mode_t umask(mode_t mask)
{
__ESBMC_HIDE:;
  static _Bool known = 0;
  static mode_t current;
  __ESBMC_atomic_begin();
  mode_t old = known ? current : (mode_t)(nondet_uint() & 0777);
  current = mask & 0777;
  known = 1;
  __ESBMC_atomic_end();
  return old;
}
#endif
