#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <stddef.h>
#  include <stdint.h>
#  include <sys/types.h>

// Not taken from <sys/uio.h> and <unistd.h>, which clash on macOS. On glibc,
// <sys/types.h> has already brought in the bundled <sys/socket.h>.
#  ifndef __iovec_defined
struct iovec
{
  void *iov_base;
  size_t iov_len;
};
#  endif
ssize_t read(int fd, void *buf, size_t count);
ssize_t write(int fd, const void *buf, size_t count);

/* The sum of the lengths, or -1 with errno set. */
static ssize_t __esbmc_iov_total(const struct iovec *iov, int count)
{
__ESBMC_HIDE:;
  size_t total = 0;
  if (count <= 0)
  {
    errno = EINVAL;
    return -1;
  }
  for (int i = 0; i < count; i++)
  {
    if (iov[i].iov_len > PTRDIFF_MAX - total)
    {
      errno = EINVAL;
      return -1;
    }
    total += iov[i].iov_len;
  }
  return total;
}

/* Like one read into all buffers: each is filled before the next one. */
ssize_t readv(int fd, const struct iovec *iov, int count)
{
__ESBMC_HIDE:;
  if (__esbmc_iov_total(iov, count) == -1)
    return -1;
  ssize_t done = 0;
  for (int i = 0; i < count; i++)
  {
    if (!iov[i].iov_len)
      continue;
    ssize_t n = read(fd, iov[i].iov_base, iov[i].iov_len);
    if (n == -1)
      return done ? done : -1;
    done += n;
    if ((size_t)n < iov[i].iov_len)
      break;
  }
  return done;
}

ssize_t writev(int fd, const struct iovec *iov, int count)
{
__ESBMC_HIDE:;
  if (__esbmc_iov_total(iov, count) == -1)
    return -1;
  ssize_t done = 0;
  for (int i = 0; i < count; i++)
  {
    if (!iov[i].iov_len)
      continue;
    ssize_t n = write(fd, iov[i].iov_base, iov[i].iov_len);
    if (n == -1)
      return done ? done : -1;
    done += n;
    if ((size_t)n < iov[i].iov_len)
      break;
  }
  return done;
}
#endif
