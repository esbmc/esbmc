#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <strings.h>
#  include <locale.h>
#  if defined(__APPLE__)
#    include <xlocale.h>
#  endif
#endif
#include <ctype.h>
#include <stddef.h>
#include <string.h>

#undef tolower
#undef bcopy
#undef bzero

/* Each of these scans on the unsigned counterpart: right-shifting a negative
 * signed value is implementation-defined (C11 6.5.7p5), and the conversion is
 * value-preserving on the bit pattern the scan is looking at. */

int ffs(int x)
{
__ESBMC_HIDE:;
  if (x == 0)
    return 0;

  unsigned v = (unsigned)x;
  int pos = 1;
  while ((v & 1) == 0)
  {
    v >>= 1;
    pos++;
  }

  return pos;
}

int ffsl(long x)
{
__ESBMC_HIDE:;
  if (x == 0)
    return 0;

  unsigned long v = (unsigned long)x;
  int pos = 1;
  while ((v & 1) == 0)
  {
    v >>= 1;
    pos++;
  }

  return pos;
}

int ffsll(long long x)
{
__ESBMC_HIDE:;
  if (x == 0)
    return 0;

  unsigned long long v = (unsigned long long)x;
  int pos = 1;
  while ((v & 1) == 0)
  {
    v >>= 1;
    pos++;
  }

  return pos;
}

int strncasecmp(const char *s1, const char *s2, size_t n)
{
__ESBMC_HIDE:;
  const unsigned char *p1 = (const unsigned char *)s1;
  const unsigned char *p2 = (const unsigned char *)s2;
  for (size_t i = 0; i < n; i++)
  {
    int c1 = tolower(p1[i]);
    int c2 = tolower(p2[i]);
    if (c1 != c2 || c1 == 0)
      return c1 - c2;
  }
  return 0;
}

int strcasecmp(const char *s1, const char *s2)
{
__ESBMC_HIDE:;
  return strncasecmp(s1, s2, (size_t)-1);
}

void bcopy(const void *src, void *dst, size_t n)
{
__ESBMC_HIDE:;
  memmove(dst, src, n);
}

void bzero(void *s, size_t n)
{
__ESBMC_HIDE:;
  memset(s, 0, n);
}

void explicit_bzero(void *s, size_t n)
{
__ESBMC_HIDE:;
  memset(s, 0, n);
}

int bcmp(const void *s1, const void *s2, size_t n)
{
__ESBMC_HIDE:;
  return memcmp(s1, s2, n);
}

char *index(const char *s, int c)
{
__ESBMC_HIDE:;
  return strchr(s, c);
}

char *rindex(const char *s, int c)
{
__ESBMC_HIDE:;
  return strrchr(s, c);
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
/* Only the C locale is modelled, as for tolower. */
int strncasecmp_l(const char *s1, const char *s2, size_t n, locale_t loc)
{
__ESBMC_HIDE:;
  return strncasecmp(s1, s2, n);
}

int strcasecmp_l(const char *s1, const char *s2, locale_t loc)
{
__ESBMC_HIDE:;
  return strncasecmp(s1, s2, (size_t)-1);
}
#endif
