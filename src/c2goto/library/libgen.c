#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <stddef.h>
#  include <string.h>

// glibc's <libgen.h> renames basename: <string.h> has another function of that
// name.
#  ifdef __APPLE__
#    define __ESBMC_POSIX_BASENAME basename
#  else
#    define __ESBMC_POSIX_BASENAME __xpg_basename
char *basename(const char *path)
{
__ESBMC_HIDE:;
  const char *slash = strrchr(path, '/');
  return (char *)(slash ? slash + 1 : path);
}
#  endif

/* The length of the first LEN characters of PATH without the slashes at their
 * end. The slash that starts a path stays. */
static size_t __esbmc_skip_slashes(const char *path, size_t len)
{
__ESBMC_HIDE:;
  while (len > 1 && path[len - 1] == '/')
    len--;
  return len;
}

/* Both cut PATH, as in glibc, and return a part of it. */
char *__ESBMC_POSIX_BASENAME(char *path)
{
__ESBMC_HIDE:;
  if (!path || !*path)
    return ".";
  size_t len = __esbmc_skip_slashes(path, strlen(path));
  if (path[len])
    path[len] = 0;
  size_t start = len - 1;
  while (start > 0 && path[start - 1] != '/')
    start--;
  return path + start;
}

char *dirname(char *path)
{
__ESBMC_HIDE:;
  size_t len = path ? __esbmc_skip_slashes(path, strlen(path)) : 0;
  while (len > 0 && path[len - 1] != '/')
    len--;
  if (!len)
    return ".";
  len = __esbmc_skip_slashes(path, len);
  if (path[len])
    path[len] = 0;
  return path;
}
#endif
