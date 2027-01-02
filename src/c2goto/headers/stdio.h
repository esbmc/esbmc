#pragma once

#include <__esbmc/stddefs.h>
#include <stddef.h> /* size_t, NULL */
#include <stdarg.h> /* va_list */

/* glibc/Apple expose __int64_t via stdio.h; replicate since our bundled header skips that chain. */
#ifndef _WIN32
# if defined(__linux__) && defined(__LP64__)
typedef long __int64_t;
# else
__extension__ typedef long long __int64_t;
# endif
#endif

/* POSIX has <stdio.h> define off_t. Take it from where the C library does, for
 * <sys/types.h> would also define names that the program may use. */
#if defined(__APPLE__)
#  include <sys/_types/_off_t.h>
#elif defined(__GLIBC__) || __has_include(<bits/types.h>)
#  include <bits/types.h>
#  ifndef __off_t_defined
#    ifdef __USE_FILE_OFFSET64
typedef __off64_t off_t;
#    else
typedef __off_t off_t;
#    endif
#    define __off_t_defined
#  endif
#elif !defined(_WIN32)
#  include <sys/types.h>
#endif

__ESBMC_C_CPP_BEGIN

/*
 * Opaque FILE type.  Must be a complete type so that sizeof(FILE) compiles
 * in io.c (e.g. malloc(sizeof(FILE))).  The exact layout is irrelevant for
 * verification — ESBMC never reads its fields.
 */
#if defined(__FILE_defined) || defined(__DEFINED_FILE)
/* A header such as <pwd.h> declared FILE first, in glibc and musl as
 * struct _IO_FILE. */
#  ifndef __struct_FILE_defined
#    define __struct_FILE_defined 1
struct _IO_FILE
{
  unsigned char __dummy[64];
};
#  endif
#else
/* Keep those headers from declaring it again. */
#  define __FILE_defined 1
#  define __DEFINED_FILE
typedef struct __esbmc_file_t
{
  unsigned char __dummy[64];
} FILE;
#endif

/* Standard streams */
extern FILE *stdin;
extern FILE *stdout;
extern FILE *stderr;

#define EOF (-1)
#define BUFSIZ 8192
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#define FILENAME_MAX 4096
#define FOPEN_MAX 16
#define L_tmpnam 20
#define TMP_MAX 238328

/* setvbuf buffering modes, C17 7.21.1 */
#define _IOFBF 0
#define _IOLBF 1
#define _IONBF 2

/* C17 7.21.1: an object type holding a stream's position. Opaque here; only
   fgetpos/fsetpos consume it. */
typedef long fpos_t;

/* printf family — plain declarations so ESBMC's do_function_call sees the
 * base_name "printf" and routes them through symex_printf rather than
 * leaving them uninterpreted (the Windows SDK expands printf to an inline
 * calling __stdio_common_vfprintf, which ESBMC has no model for). */
int printf(const char *__ESBMC_restrict format, ...);
int fprintf(FILE *__ESBMC_restrict stream, const char *__ESBMC_restrict format,
            ...);
int sprintf(char *__ESBMC_restrict str, const char *__ESBMC_restrict format,
            ...);
int snprintf(
  char *__ESBMC_restrict str,
  size_t size,
  const char *__ESBMC_restrict format,
  ...);
int dprintf(int fd, const char *__ESBMC_restrict format, ...);

int vprintf(const char *__ESBMC_restrict format, va_list ap);
int vfprintf(
  FILE *__ESBMC_restrict stream,
  const char *__ESBMC_restrict format,
  va_list ap);
int vsprintf(
  char *__ESBMC_restrict str,
  const char *__ESBMC_restrict format,
  va_list ap);
int vsnprintf(
  char *__ESBMC_restrict str,
  size_t size,
  const char *__ESBMC_restrict format,
  va_list ap);

/* scanf family */
int scanf(const char *__ESBMC_restrict format, ...);
int fscanf(
  FILE *__ESBMC_restrict stream,
  const char *__ESBMC_restrict format,
  ...);
int sscanf(
  const char *__ESBMC_restrict str,
  const char *__ESBMC_restrict format,
  ...);

/* File operations */
FILE *fopen(
  const char *__ESBMC_restrict pathname,
  const char *__ESBMC_restrict mode);
FILE *freopen(
  const char *__ESBMC_restrict pathname,
  const char *__ESBMC_restrict mode,
  FILE *__ESBMC_restrict stream);
FILE *fdopen(int fd, const char *mode);
FILE *fmemopen(void *buf, size_t size, const char *mode);
int fclose(FILE *stream);
int fflush(FILE *stream);
size_t fread(
  void *__ESBMC_restrict ptr,
  size_t size,
  size_t nmemb,
  FILE *__ESBMC_restrict stream);
size_t fwrite(
  const void *__ESBMC_restrict ptr,
  size_t size,
  size_t nmemb,
  FILE *__ESBMC_restrict stream);
int fseek(FILE *stream, long offset, int whence);
long ftell(FILE *stream);
void rewind(FILE *stream);
int fgetpos(FILE *__ESBMC_restrict stream, fpos_t *__ESBMC_restrict pos);
int fsetpos(FILE *stream, const fpos_t *pos);
int feof(FILE *stream);
int ferror(FILE *stream);
void clearerr(FILE *stream);
int fileno(FILE *stream);
int fpurge(FILE *stream);

/* Character I/O */
int fgetc(FILE *stream);
int fputc(int c, FILE *stream);
int getc(FILE *stream);
int putc(int c, FILE *stream);
int getchar(void);
int putchar(int c);
char *fgets(char *__ESBMC_restrict str, int n, FILE *__ESBMC_restrict stream);
int fputs(const char *__ESBMC_restrict str, FILE *__ESBMC_restrict stream);
char *gets(char *str);
int puts(const char *str);
int getw(FILE *stream);
int ungetc(int c, FILE *stream);

/* getline and getdelim are POSIX.1-2008, which also has <stdio.h> expose ssize_t. Guards
 * and spelling as in <sys/socket.h>, so including both is not a redefinition. */
#if !defined(_SSIZE_T_DEFINED) && !defined(__ssize_t_defined) &&               \
  !defined(_SSIZE_T)
#define _SSIZE_T_DEFINED
#define __ssize_t_defined
#define _SSIZE_T
#ifdef __APPLE__
typedef long ssize_t;
#else
typedef __PTRDIFF_TYPE__ ssize_t;
#endif
#endif

ssize_t getline(
  char **__ESBMC_restrict lineptr,
  size_t *__ESBMC_restrict n,
  FILE *__ESBMC_restrict stream);
ssize_t getdelim(
  char **__ESBMC_restrict lineptr,
  size_t *__ESBMC_restrict n,
  int delim,
  FILE *__ESBMC_restrict stream);

/* Misc */
int remove(const char *pathname);
int rename(const char *oldpath, const char *newpath);
FILE *tmpfile(void);
char *tmpnam(char *str);
char *tempnam(const char *directory, const char *prefix);
void perror(const char *s);
void setbuf(FILE *__ESBMC_restrict stream, char *__ESBMC_restrict buf);
int setvbuf(
  FILE *__ESBMC_restrict stream,
  char *__ESBMC_restrict buf,
  int mode,
  size_t size);

#ifndef _WIN32
/* POSIX.1-2008 */
FILE *popen(const char *command, const char *mode);
int pclose(FILE *stream);
int getc_unlocked(FILE *stream);
int getchar_unlocked(void);
int putc_unlocked(int c, FILE *stream);
int putchar_unlocked(int c);
void flockfile(FILE *stream);
int ftrylockfile(FILE *stream);
void funlockfile(FILE *stream);
int fseeko(FILE *stream, off_t offset, int whence);
off_t ftello(FILE *stream);
#endif

/* glibc and macOS declare these unless only ISO C is asked for. */
#if !defined(_WIN32) && (!defined(__STRICT_ANSI__) || defined(_GNU_SOURCE))
#ifdef __APPLE__
int setlinebuf(FILE *stream);
void setbuffer(FILE *stream, char *buf, int size);
#else
void setlinebuf(FILE *stream);
void setbuffer(
  FILE *__ESBMC_restrict stream,
  char *__ESBMC_restrict buf,
  size_t size);
int fgetc_unlocked(FILE *stream);
int fputc_unlocked(int c, FILE *stream);
int fflush_unlocked(FILE *stream);
size_t fread_unlocked(
  void *__ESBMC_restrict ptr,
  size_t size,
  size_t nmemb,
  FILE *__ESBMC_restrict stream);
size_t fwrite_unlocked(
  const void *__ESBMC_restrict ptr,
  size_t size,
  size_t nmemb,
  FILE *__ESBMC_restrict stream);
#endif
#endif

/* glibc declares these for _GNU_SOURCE only, so that another program can
 * define a function of the same name. */
#if !defined(_WIN32) && (defined(_GNU_SOURCE) || defined(__APPLE__))
int asprintf(
  char **__ESBMC_restrict strp,
  const char *__ESBMC_restrict format,
  ...);
int vasprintf(
  char **__ESBMC_restrict strp,
  const char *__ESBMC_restrict format,
  va_list ap);
#endif

__ESBMC_C_CPP_END
