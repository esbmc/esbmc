#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <limits.h>
#  include <stdlib.h>
#  include <unistd.h>

void __VERIFIER_nondet_memory(void *mem, size_t size);
// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* Writes SIZE bytes, without a loop for an array of that size or of one more:
 * `readlink(path, buf, sizeof(buf) - 1)` leaves room for a null character. */
static void __esbmc_any_bytes(char *buf, size_t size)
{
__ESBMC_HIDE:;
  if (
    __ESBMC_POINTER_OFFSET(buf) == 0 &&
    size + 1 == __builtin_object_size(buf, 0))
  {
    char last = buf[size];
    __VERIFIER_nondet_memory(buf, size + 1);
    buf[size] = last;
  }
  else
    __VERIFIER_nondet_memory(buf, size);
}

/* Writes any string that fits in SIZE bytes, with its null character. What
 * follows it is not specified. */
static void __esbmc_any_string(char *buf, size_t size)
{
__ESBMC_HIDE:;
  size_t len = nondet_ulong();
  __ESBMC_assume(len < size);
  __esbmc_any_bytes(buf, size);
  buf[len] = 0;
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

#  ifdef __APPLE__
int getdomainname(char *name, int len)
#  else
int getdomainname(char *name, size_t len)
#  endif
{
__ESBMC_HIDE:;
  return gethostname(name, len);
}

/* Like gethostname, but these return the error. */
static int __esbmc_read_name(char *name, size_t len)
{
__ESBMC_HIDE:;
  if (!len || nondet_bool())
  {
    int error = nondet_int();
    __ESBMC_assume(error > 0);
    return error;
  }
  __esbmc_any_string(name, len);
  return 0;
}

int ttyname_r(int fd, char *name, size_t len)
{
__ESBMC_HIDE:;
  return __esbmc_read_name(name, len);
}

int getlogin_r(char *name, size_t len)
{
__ESBMC_HIDE:;
  return __esbmc_read_name(name, len);
}

/* Returns the size of the whole value, or 0 if NAME has none. */
size_t confstr(int name, char *buf, size_t len)
{
__ESBMC_HIDE:;
  size_t size = nondet_ulong();
  if (!size)
  {
    if (nondet_bool())
      __ESBMC_fail_errno();
    return 0;
  }
  if (buf && len)
    __esbmc_any_string(buf, size < len ? size : len);
  return size;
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
  __esbmc_any_bytes(buf, size);
  return (ssize_t)len;
}

/* Any string, as getenv returns, or a null pointer. */
static char *__esbmc_text_or_error(void)
{
__ESBMC_HIDE:;
  size_t size = nondet_ulong();
  if (!size)
  {
    __ESBMC_fail_errno();
    return NULL;
  }
  char *text = __ESBMC_alloca(size);
  text[size - 1] = 0;
  return text;
}

char *ttyname(int fd)
{
__ESBMC_HIDE:;
  return __esbmc_text_or_error();
}

char *getlogin(void)
{
__ESBMC_HIDE:;
  return __esbmc_text_or_error();
}
#endif
