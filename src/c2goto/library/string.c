#include <string.h>
#include <stdlib.h>
#include <ctype.h>

int strncasecmp(const char *s1, const char *s2, size_t n);

#undef strcpy
#undef stpcpy
#undef strlcpy
#undef memccpy
#undef strncpy
#undef stpncpy
#undef mempcpy
#undef strcat
#undef strncat
#undef strlen
#undef strnlen
#undef strcmp
#undef strncmp
#undef strchr
#undef strrchr
#undef strspn
#undef strcspn
#undef strpbrk
#undef strstr
#undef strtok
#undef strtok_r
#undef memchr
#undef memcmp
#undef memset
#undef memcpy
#undef memmove
#undef memchr

char *strcpy(char *dst, const char *src)
{
__ESBMC_HIDE:;
  // Ensure src pointer is non-null
  __ESBMC_assert(src != NULL, "Source pointer is null");

  // Constant propagation-friendly loop
  for (size_t i = 0;; ++i)
  {
    // Copy each character including the null terminator
    dst[i] = src[i];

    // Break when null terminator is copied
    if (src[i] == '\0')
      break;
  }

  return dst;
}

char *stpcpy(char *dst, const char *src)
{
__ESBMC_HIDE:;
  __ESBMC_assert(src != NULL, "Source pointer is null");
  size_t i = 0;
  for (;; ++i)
  {
    dst[i] = src[i];
    if (src[i] == '\0')
      break;
  }
  return dst + i;
}

size_t strlcpy(char *dst, const char *src, size_t n)
{
__ESBMC_HIDE:;
  __ESBMC_assert(src != NULL, "Source pointer is null");
  size_t len = strlen(src);
  if (n != 0)
  {
    size_t copy = len < n - 1 ? len : n - 1;
    for (size_t i = 0; i < copy; ++i)
      dst[i] = src[i];
    dst[copy] = '\0';
  }
  return len;
}

void *memccpy(void *dst, const void *src, int c, size_t n)
{
__ESBMC_HIDE:;
  unsigned char *d = (unsigned char *)dst;
  const unsigned char *s = (const unsigned char *)src;
  for (size_t i = 0; i < n; ++i)
  {
    d[i] = s[i];
    if (s[i] == (unsigned char)c)
      return d + i + 1;
  }
  return NULL;
}

char *strncpy(char *dst, const char *src, size_t n)
{
__ESBMC_HIDE:;
  char *start = dst;
  size_t copied = 0;

  while (copied < n && src[copied] != '\0')
  {
    dst[copied] = src[copied];
    copied++;
  }

  if (copied < n)
    memset(dst + copied, 0, n - copied);

  return start;
}

char *strcat(char *dst, const char *src)
{
__ESBMC_HIDE:;
  strcpy(dst + strlen(dst), src);
  return dst;
}

char *strncat(char *dst, const char *src, size_t n)
{
__ESBMC_HIDE:;
  char *start = dst;

  while (*dst++)
    ;
  dst--;

  while (n--)
    if (!(*dst++ = *src++))
      return start;

  *dst = '\0';
  return start;
}

size_t strlen(const char *s)
{
__ESBMC_HIDE:;
  size_t len = 0;
  while (s[len] != 0)
    len++;
  return len;
}

size_t strnlen(const char *s, size_t maxlen)
{
__ESBMC_HIDE:;
  size_t len = 0;
  while (len < maxlen && s[len] != 0)
    len++;
  return len;
}

static void __restrict_ranges_check(
  const char *dst,
  size_t written,
  const char *src,
  size_t read)
{
__ESBMC_HIDE:;
  size_t d = __ESBMC_POINTER_OFFSET(dst);
  size_t s = __ESBMC_POINTER_OFFSET(src);
  __ESBMC_assert(
    !__ESBMC_same_object(dst, src) ||
      (d >= s ? d - s >= read : s - d >= written),
    "restrict pointer aliasing");
}

/* --restrict-check calls __strncpy_restrict_check and __strncat_restrict_check
 * at the entry of strncpy and strncat (C11 7.24.2.4p2, 7.24.3.2p2). */
void __strncpy_restrict_check(const char *dst, const char *src, size_t n)
{
__ESBMC_HIDE:;
  size_t len = strnlen(src, n);
  __restrict_ranges_check(dst, n, src, len < n ? len + 1 : n);
}

void __strncat_restrict_check(const char *dst, const char *src, size_t n)
{
__ESBMC_HIDE:;
  size_t len = strnlen(src, n);
  __restrict_ranges_check(
    dst + strlen(dst), len + 1, src, len < n ? len + 1 : n);
}

int strcmp(const char *p1, const char *p2)
{
__ESBMC_HIDE:;
  const unsigned char *s1 = (const unsigned char *)p1;
  const unsigned char *s2 = (const unsigned char *)p2;
  unsigned char c1, c2;

  do
  {
    c1 = (unsigned char)*s1++;
    c2 = (unsigned char)*s2++;
    if (c1 == '\0')
      return c1 - c2;
  } while (c1 == c2);

  return c1 - c2;
}

int strncmp(const char *s1, const char *s2, size_t n)
{
__ESBMC_HIDE:;
  /* C11/C17 7.24.4.4: compare "not more than n characters". For n == 0 no
   * characters are examined, so the result is 0 and neither pointer is read
   * (a read here would be out of bounds at a one-past-the-end pointer). */
  if (n == 0)
    return 0;

  size_t i = 0;
  unsigned char ch1, ch2;
  do
  {
    ch1 = s1[i];
    ch2 = s2[i];

    if (ch1 == ch2)
    {
    }
    else if (ch1 < ch2)
      return -1;
    else
      return 1;

    i++;
  } while (ch1 != 0 && ch2 != 0 && i < n);
  return 0;
}

char *strchr(const char *s, int ch)
{
__ESBMC_HIDE:;
  while (*s && *s != (char)ch)
    s++;
  if (*s == (char)ch)
    return (char *)s;
  return NULL;
}

char *strrchr(const char *s, int c)
{
__ESBMC_HIDE:;
  const char *found, *p;

  c = (unsigned char)c;

  /* Since strchr is fast, we use it rather than the obvious loop.  */

  if (c == '\0')
    return strchr(s, '\0');

  found = NULL;
  while ((p = strchr(s, c)) != NULL)
  {
    found = p;
    s = p + 1;
  }

  return (char *)found;
}

size_t strspn(const char *s, const char *accept)
{
__ESBMC_HIDE:;
  const char *p;
  const char *a;
  size_t count = 0;

  for (p = s; *p != '\0'; ++p)
  {
    for (a = accept; *a != '\0'; ++a)
      if (*p == *a)
        break;
    if (*a == '\0')
      return count;
    else
      ++count;
  }

  return count;
}

size_t strcspn(const char *s, const char *reject)
{
__ESBMC_HIDE:;
  size_t count = 0;

  while (*s != '\0')
    if (strchr(reject, *s++) == NULL)
      ++count;
    else
      return count;

  return count;
}

char *stpncpy(char *dst, const char *src, size_t n)
{
__ESBMC_HIDE:;
  size_t len = strnlen(src, n);
  strncpy(dst, src, n);
  return dst + len;
}

void *mempcpy(void *dst, const void *src, size_t n)
{
__ESBMC_HIDE:;
  return (char *)memcpy(dst, src, n) + n;
}

char *strchrnul(const char *s, int c)
{
__ESBMC_HIDE:;
  while (*s && *s != (char)c)
    s++;
  return (char *)s;
}

void *memrchr(const void *s, int c, size_t n)
{
__ESBMC_HIDE:;
  const unsigned char *p = s;
  while (n != 0)
    if (p[--n] == (unsigned char)c)
      return (void *)(p + n);
  return NULL;
}

char *strcasestr(const char *haystack, const char *needle)
{
__ESBMC_HIDE:;
  size_t n = strlen(needle);
  do
    if (strncasecmp(haystack, needle, n) == 0)
      return (char *)haystack;
  while (*haystack++);
  return NULL;
}

void *memmem(const void *haystack, size_t hlen, const void *needle, size_t nlen)
{
__ESBMC_HIDE:;
  const char *p = haystack;
  for (; nlen <= hlen; p++, hlen--)
    if (memcmp(p, needle, nlen) == 0)
      return (void *)p;
  return NULL;
}

char *strpbrk(const char *s, const char *accept)
{
__ESBMC_HIDE:;
  while (*s != '\0')
  {
    const char *a = accept;
    while (*a != '\0')
      if (*a++ == *s)
        return (char *)s;
    ++s;
  }

  return NULL;
}

char *strstr(const char *str1, const char *str2)
{
__ESBMC_HIDE:;
  char *cp = (char *)str1;
  char *s1, *s2;

  if (!*str2)
    return (char *)str1;

  while (*cp)
  {
    s1 = cp;
    s2 = (char *)str2;

    while (*s1 && *s2 && !(*s1 - *s2))
      s1++, s2++;
    if (!*s2)
      return cp;
    cp++;
  }

  return NULL;
}

/* As in glibc, *saveptr is left at the end of the string after the last token.
 */
char *strtok_r(char *str, const char *delim, char **saveptr)
{
__ESBMC_HIDE:;
  if (!str)
    str = *saveptr;
  str += strspn(str, delim);
  char *end = str + strcspn(str, delim);
  *saveptr = *end ? end + 1 : end;
  if (end == str)
    return NULL;
  *end = '\0';
  return str;
}

char *strtok(char *str, const char *delim)
{
__ESBMC_HIDE:;
  static char *p = 0;
  if (!str && !p)
    return 0;
  return strtok_r(str, delim, &p);
}

char *strsep(char **stringp, const char *delim)
{
__ESBMC_HIDE:;
  char *begin = *stringp;
  if (begin == NULL)
    return NULL;
  char *end = strpbrk(begin, delim);
  if (end)
  {
    *end = '\0';
    *stringp = end + 1;
  }
  else
    *stringp = NULL;
  return begin;
}

char *strdup(const char *str)
{
__ESBMC_HIDE:;
  size_t bufsz;
  bufsz = (strlen(str) + 1);
  char *cpy = (char *)malloc(bufsz * sizeof(char));
  if (cpy == ((void *)0))
    return 0;
  strcpy(cpy, str);
  return cpy;
}

char *strndup(const char *str, size_t n)
{
__ESBMC_HIDE:;
  size_t len = 0;
  while (len < n && str[len] != '\0')
    ++len;
  char *cpy = (char *)malloc(len + 1);
  if (cpy == ((void *)0))
    return 0;
  size_t i = 0;
  while (i < n && str[i] != '\0')
  {
    cpy[i] = str[i];
    ++i;
  }
  cpy[i] = '\0';
  return cpy;
}

void *__memcpy_impl(void *dst, const void *src, size_t n)
{
__ESBMC_HIDE:;
  char *cdst = dst;
  const char *csrc = src;
  size_t i = 0;
  while (i < n)
  {
    cdst[i] = csrc[i];
    ++i;
  }
  return dst;
}

void *memcpy(void *dst, const void *src, size_t n)
{
__ESBMC_HIDE:;
  void *hax = &__memcpy_impl;
  (void)hax;
  return __ESBMC_memcpy(dst, src, n);
}

void *__memset_impl(void *s, int c, size_t n)
{
__ESBMC_HIDE:;
  char *sp = s;
  for (size_t i = 0; i < n; i++)
    sp[i] = c;
  return s;
}

void *memset(void *s, int c, size_t n)
{
__ESBMC_HIDE:;
  void *hax = &__memset_impl;
  (void)hax;
  return __ESBMC_memset(s, c, n);
}

void *__memmove_impl(void *dest, const void *src, size_t n)
{
__ESBMC_HIDE:;
  char *cdest = dest;
  const char *csrc = src;
  if (dest - src >= n)
  {
    size_t i = 0;
    while (i < n)
    {
      cdest[i] = csrc[i];
      ++i;
    }
  }
  else
  {
    size_t i = n;
    while (i > 0)
    {
      cdest[i - 1] = csrc[i - 1];
      --i;
    }
  }
  return dest;
}

void *memmove(void *dest, const void *src, size_t n)
{
__ESBMC_HIDE:;
  void *hax = &__memmove_impl;
  (void)hax;
  return __ESBMC_memmove(dest, src, n);
}

int __memcmp_impl(const void *s1, const void *s2, size_t n)
{
__ESBMC_HIDE:;
  int res = 0;
  const unsigned char *sc1 = s1, *sc2 = s2;
  // C17 7.24.4.1p2 compares the first n characters of both objects, with no
  // early stop as strncmp has, so all n bytes must be readable (#9449).
  if (n != 0)
  {
    unsigned char last1 = sc1[n - 1], last2 = sc2[n - 1];
    (void)last1;
    (void)last2;
  }
  while (n != 0)
  {
    res = (*sc1++) - (*sc2++);
    if (res != 0)
      return res;
    n--;
  }
  return res;
}

int memcmp(const void *s1, const void *s2, size_t n)
{
__ESBMC_HIDE:;
  void *hax = &__memcmp_impl;
  (void)hax;
  return __ESBMC_memcmp(s1, s2, n);
}

void *__memchr_impl(const void *buf, int ch, size_t n)
{
__ESBMC_HIDE:;
  while (n && (*(unsigned char *)buf != (unsigned char)ch))
  {
    buf = (unsigned char *)buf + 1;
    n--;
  }

  return (n ? (void *)buf : NULL);
}

void *memchr(const void *buf, int ch, size_t n)
{
__ESBMC_HIDE:;
  void *hax = &__memchr_impl;
  (void)hax;
  return __ESBMC_memchr(buf, ch, n);
}

/* The fortified forms that _FORTIFY_SOURCE and the SDK of macOS call. DSTLEN is
 * the size of the destination, or (size_t)-1 if the compiler cannot tell. */
void *__memcpy_chk(void *dst, const void *src, size_t n, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(n <= dstlen, "buffer overflow in memcpy");
  return memcpy(dst, src, n);
}

void *__memmove_chk(void *dst, const void *src, size_t n, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(n <= dstlen, "buffer overflow in memmove");
  return memmove(dst, src, n);
}

void *__memset_chk(void *s, int c, size_t n, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(n <= dstlen, "buffer overflow in memset");
  return memset(s, c, n);
}

char *__strcpy_chk(char *dst, const char *src, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(strlen(src) < dstlen, "buffer overflow in strcpy");
  return strcpy(dst, src);
}

char *__stpcpy_chk(char *dst, const char *src, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(strlen(src) < dstlen, "buffer overflow in stpcpy");
  return stpcpy(dst, src);
}

char *__strncpy_chk(char *dst, const char *src, size_t n, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(n <= dstlen, "buffer overflow in strncpy");
  return strncpy(dst, src, n);
}

char *__strcat_chk(char *dst, const char *src, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    strlen(dst) + strlen(src) < dstlen, "buffer overflow in strcat");
  return strcat(dst, src);
}

char *__strncat_chk(char *dst, const char *src, size_t n, size_t dstlen)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    strlen(dst) + strnlen(src, n) < dstlen, "buffer overflow in strncat");
  return strncat(dst, src, n);
}
