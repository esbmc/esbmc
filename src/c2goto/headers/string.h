
#pragma once

#include <__esbmc/stddefs.h>

#include <stddef.h> /* size_t */

__ESBMC_C_CPP_BEGIN

char *strcpy(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src);
char *strncpy(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src, size_t n);
char *strcat(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src);
char *strncat(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src, size_t n);
size_t strlen(const char *s);
int strcmp(const char *p1, const char *p2);
int strncmp(const char *s1, const char *s2, size_t n);
char *strchr(const char *s, int ch);
char *strrchr(const char *s, int c);
size_t strspn(const char *s, const char *accept);
size_t strcspn(const char *s, const char *reject);
char *strpbrk(const char *s, const char *accept);
char *strstr(const char *str1, const char *str2);
char *strtok(char *__ESBMC_restrict str, const char *__ESBMC_restrict delim);
char *strtok_r(char *__ESBMC_restrict str, const char *__ESBMC_restrict delim, char **__ESBMC_restrict saveptr);
char *strsep(char **__ESBMC_restrict stringp, const char *__ESBMC_restrict delim);
char *strdup(const char *str);
char *strndup(const char *str, size_t n);
char *strerror(int errnum);
char *strsignal(int sig);
void *memcpy(void *__ESBMC_restrict dst, const void *__ESBMC_restrict src, size_t n);
void *memset(void *s, int c, size_t n);
void *memmove(void *dest, const void *src, size_t n);
int memcmp(const void *s1, const void *s2, size_t n);
void *memchr(const void *buf, int ch, size_t n);
size_t strxfrm (char *__ESBMC_restrict dst, const char *__ESBMC_restrict src, size_t n);
int strcoll (const char *s1, const char *s2);
char *stpncpy(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src, size_t n);

/* glibc and macOS declare these unless only ISO C is asked for. */
#if !defined(_WIN32) && (!defined(__STRICT_ANSI__) || defined(_GNU_SOURCE))
void *memccpy(void *__ESBMC_restrict dst, const void *__ESBMC_restrict src, int c, size_t n);
char *stpcpy(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src);
size_t strnlen(const char *s, size_t n);
#endif

/* _GNU_SOURCE selects a version that returns the text. POSIX's version goes by
 * the name that glibc gives it, as the model of each has its own result type. */
#if defined(__linux__) && defined(_GNU_SOURCE)
char *strerror_r(int errnum, char *buf, size_t n);
#elif !defined(_WIN32) && \
  (!defined(__STRICT_ANSI__) || defined(_POSIX_C_SOURCE) || defined(_XOPEN_SOURCE))
int __xpg_strerror_r(int errnum, char *buf, size_t n);
#  define strerror_r __xpg_strerror_r
#endif

/* glibc declares these for _GNU_SOURCE only, so that another program can
 * define a function of the same name. */
#if defined(_GNU_SOURCE) || defined(__APPLE__)
void *mempcpy(void *__ESBMC_restrict dst, const void *__ESBMC_restrict src, size_t n);
char *strchrnul(const char *s, int c);
void *memrchr(const void *s, int c, size_t n);
char *strcasestr(const char *haystack, const char *needle);
void *memmem(const void *haystack, size_t hlen, const void *needle, size_t nlen);
/* New in glibc 2.38, so older programs define their own. */
size_t strlcpy(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src, size_t n);
size_t strlcat(char *__ESBMC_restrict dst, const char *__ESBMC_restrict src, size_t n);
#endif

__ESBMC_C_CPP_END

#if (!defined(__STRICT_ANSI__) || defined(_GNU_SOURCE)) &&                     \
  __has_include(<strings.h>)
#  include <strings.h>
#endif
