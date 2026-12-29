#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <unistd.h>

/* POSIX.1-2017 swab: copies pairs of bytes, each pair in reverse order. An odd
 * last byte is not copied here; POSIX leaves open what becomes of it. */
void swab(const void *__restrict from, void *__restrict to, ssize_t count)
{
__ESBMC_HIDE:;
  const char *source = from;
  char *target = to;
  for (ssize_t i = 0; i + 1 < count; i += 2)
  {
    char first = source[i];
    target[i] = source[i + 1];
    target[i + 1] = first;
  }
}
#endif
