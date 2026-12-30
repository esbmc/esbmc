#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <sys/stat.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* What the file system knows of a file is not modelled, so any status is
 * possible. The members are not limited: their types depend on the system and
 * on macros such as _FILE_OFFSET_BITS, so the program's struct can differ. */
static int __esbmc_file_status(struct stat *buf)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct stat status;
  *buf = status;
  return 0;
}

int stat(const char *path, struct stat *buf)
{
__ESBMC_HIDE:;
  return __esbmc_file_status(buf);
}

int lstat(const char *path, struct stat *buf)
{
__ESBMC_HIDE:;
  return __esbmc_file_status(buf);
}

int fstat(int fd, struct stat *buf)
{
__ESBMC_HIDE:;
  return __esbmc_file_status(buf);
}

int fstatat(int fd, const char *path, struct stat *buf, int flag)
{
__ESBMC_HIDE:;
  return __esbmc_file_status(buf);
}
#endif
