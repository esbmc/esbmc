#ifdef _MINGW
#  define _MT /* Don't define putchar/getc/getchar for us */
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#ifdef _MINGW
#  undef feof
#  undef ferror
#endif

void __VERIFIER_nondet_memory(void *mem, size_t size);

/* True when ESBMC runs in SV-COMP mode (--sv-comp). Lowered to a constant by
 * symex from the runtime option, so fopen/fclose can skip malloc/free for
 * SV-COMP without a separate build of this model. */
_Bool __ESBMC_sv_comp(void);

#undef putchar
#undef puts
#undef getc
#undef feof
#undef ferror
#undef fileno
#undef getc_unlocked
#undef getchar_unlocked
#undef putc_unlocked
#undef putchar_unlocked
#undef getchar
#undef putc
#undef ungetc
#undef clearerr
#undef ferror_unlocked
#undef fputs_unlocked
#undef __freading

static size_t __esbmc_buffer_pending = 0;
// The error indicator of each stream, by the object its FILE pointer refers to.
// Atomic, since POSIX stdio functions lock the stream they access.
__attribute__((
  annotate("__ESBMC_inf_size"))) static _Atomic _Bool __esbmc_stream_error[1];
// The streams fmemopen opened; 0 for any other stream.
enum
{
  __ESBMC_MEM_READ_ONLY = 1,
  __ESBMC_MEM_WRITABLE = 2
};
__attribute__((annotate(
  "__ESBMC_inf_size"))) static _Atomic unsigned char __esbmc_mem_stream[1];
static int __esbmc_currently_reading = 0; // 0=not reading, 1=currently reading
static _Thread_local int __esbmc_errno = 0; // C11 7.5p2
static int __esbmc_pipe_fds[2] = {-1, -1};  // track pipe file descriptors

// Called by the models of failing POSIX functions. POSIX.1-2017 XSH 2.3 lets
// an implementation report errors it does not list, and errno values are
// positive (C11 7.5p2).
void __ESBMC_fail_errno(void)
{
__ESBMC_HIDE:;
  int error = nondet_int();
  __ESBMC_assume(error > 0);
  __esbmc_errno = error;
}

static void __esbmc_fail_fd(int fd)
{
__ESBMC_HIDE:;
  if (fd < 0)
    __esbmc_errno = 9; // EBADF
  else
    __ESBMC_fail_errno();
}

static void __esbmc_set_stream_error(FILE *stream)
{
__ESBMC_HIDE:;
  // A memory stream is taken to have room for what is written to it.
  if (
    __esbmc_mem_stream[__ESBMC_POINTER_OBJECT(stream)] != __ESBMC_MEM_WRITABLE)
    __esbmc_stream_error[__ESBMC_POINTER_OBJECT(stream)] = 1;
}

int putchar(int c)
{
__ESBMC_HIDE:;
  _Bool error;
  printf("%c", c);
  // C11 7.21.7.3p3: returns the character written, i.e. (unsigned char)c.
  return (error ? EOF : (unsigned char)c);
}

int puts(const char *s)
{
__ESBMC_HIDE:;
  _Bool error;
  int ret;
  printf("%s\n", s);
  if (error)
    ret = -1;
  else
    __ESBMC_assume(ret >= 0);
  return ret;
}

// Reads characters from the standard input (stdin)
// and stores them as a C string into str until a newline character
// or the end-of-file is reached.
// Source: https://www.cplusplus.com/reference/cstdio/gets/
char *gets(char *str)
{
__ESBMC_HIDE:;
  size_t i = 0;

  // produce a nondet number for the number of
  // characters to read from the standard input
  // which can lead to buffer overflows
  size_t size = nondet_uint();

  // add non-deterministic characters to str
  for (i = 0; i < size; i++)
  {
    // produce the non-deterministic character
    char character = nondet_char();
    // if the newline character is found, it is not copied into str
    if (character == '\n')
    {
      // append a terminating '\0' to the current position and return
      str[i] = '\0';
      return str;
    }
    // this should store the character
    str[i] = character;
  }

  // append a terminating '\0' to the last position and return
  str[size - 1] = '\0';

  return str;
}

FILE *fopen(const char *filename, const char *m)
{
__ESBMC_HIDE:;
  /* In SV-COMP mode, avoid allocating a FILE so callers that never fclose()
   * don't trip memory-leak checks; return a non-null sentinel instead. */
  if (__ESBMC_sv_comp())
    return (void *)1;
  FILE *f = malloc(sizeof(FILE));
  // The standard streams have no definition, so the solver could place one in
  // the new object. Comparing the pointers would not prevent it: symex folds
  // it.
  __ESBMC_assume(
    f == NULL || (__ESBMC_POINTER_OBJECT(f) != __ESBMC_POINTER_OBJECT(stdin) &&
                  __ESBMC_POINTER_OBJECT(f) != __ESBMC_POINTER_OBJECT(stdout) &&
                  __ESBMC_POINTER_OBJECT(f) != __ESBMC_POINTER_OBJECT(stderr)));
  if (f == NULL)
    __ESBMC_fail_errno();
  return f;
}

int fclose(FILE *stream)
{
__ESBMC_HIDE:;
  // Don't clear pending state here - let it remain for verification.
  // Mirror fopen: in SV-COMP mode the stream is a sentinel, not heap memory.
  // Outside SV-COMP, only release storage we actually allocated on the heap
  // (fopen/fdopen).  The standard streams stdin/stdout/stderr are not heap
  // objects, so free()ing them would spuriously report "invalid pointer
  // freed" even though fclose(stdout) is well-defined.  Guarding on
  // __ESBMC_is_dynamic keeps a genuine double-fclose of an fopen'd stream
  // detectable as a double free (the flag stays set after free()).
  if (!__ESBMC_sv_comp() && __ESBMC_is_dynamic[__ESBMC_POINTER_OBJECT(stream)])
    free(stream);
  int result = nondet_int();
  if (result != 0)
    __ESBMC_fail_errno();
  return result;
}

FILE *tmpfile(void)
{
__ESBMC_HIDE:;
  return fopen("", "w+b");
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
/* The caller frees the name. */
char *tempnam(const char *directory, const char *prefix)
{
__ESBMC_HIDE:;
  size_t size = nondet_ulong();
  __ESBMC_assume(size >= 2);
  char *name = nondet_bool() ? malloc(size) : NULL;
  if (!name)
  {
    __ESBMC_fail_errno();
    return NULL;
  }
  __ESBMC_assume(name[0] != 0);
  name[size - 1] = 0;
  return name;
}
#endif

/* C17 7.21.5.4: a failure to close the old file is ignored, and the error
 * indicator is cleared. */
FILE *freopen(
  const char *__restrict filename,
  const char *__restrict mode,
  FILE *__restrict stream)
{
__ESBMC_HIDE:;
  clearerr(stream);
  __esbmc_mem_stream[__ESBMC_POINTER_OBJECT(stream)] = 0;
  if (nondet_bool())
  {
    fclose(stream);
    __ESBMC_fail_errno();
    return NULL;
  }
  return stream;
}

FILE *fdopen(int handle, const char *m)
{
__ESBMC_HIDE:;
  FILE *f = malloc(sizeof(FILE));
  if (f == NULL)
    __ESBMC_fail_errno();
  return f;
}

// fgets reads a line from the specified stream and stores it
// into the string pointed to by str. It stops when either (n-1)
// characters are read, the newline character is read, or the
// end-of-file is reached, whichever comes first.
// source: https://www.cplusplus.com/reference/cstdio/fgets/
char *fgets(char *str, int size, FILE *stream)
{
__ESBMC_HIDE:;
  // Set currently reading state
  __esbmc_currently_reading = 1;

  // check for pre-conditions
  __ESBMC_assert(
    stream == stdin || stream != NULL,
    "the pointer to a file object must be a valid argument");

  // do nothing, report error
  if (size < 2)
    return NULL;

  // C17 7.21.7.2: read at most size - 1 characters, keeping a newline; on
  // end-of-file before any character, leave str unchanged and return NULL.
  int i = 0;
  while (i < size - 1)
  {
    int character = getc(stream);
    if (character == EOF)
    {
      if (i == 0)
        return NULL;
      break;
    }
    str[i++] = character;
    if (character == '\n')
      break;
  }
  str[i] = '\0';
  return str;
}

ssize_t getdelim(char **lineptr, size_t *n, int delim, FILE *stream)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    stream == stdin || stream != NULL,
    "the pointer to a file object must be a valid argument");

  /* POSIX.1-2008 makes a null lineptr or n a "shall fail" [EINVAL], not
   * undefined behaviour, so report it where the caller can see it rather than
   * as a property violation on a portable program. */
  if (lineptr == NULL || n == NULL)
  {
    __esbmc_errno = 22; // EINVAL
    return -1;
  }

  __esbmc_currently_reading = 1;

  /* Nothing left to read: -1, with *lineptr and *n as they were. POSIX allows
   * that; glibc and musl allocate before reading instead, so a program that
   * frees only after a success is correct under either and this model does
   * not pick one. */
  if (nondet_bool())
    return -1;

  /* 1 <= len <= SSIZE_MAX - 1. getline never returns 0, the cast below has to
   * stay positive, and len + 1 must not wrap at any size_t width -- an
   * unbounded draw does both on ILP32. */
  size_t len;
  __ESBMC_assume(len >= 1 && len <= (((size_t)-1) >> 1) - 1);

  /* Hand back a fresh object rather than writing into the caller's: the bytes
   * are the stream's, and keeping the old ones would let a second call prove
   * the line came back unchanged. POSIX has *lineptr malloc-allocated exactly
   * so getline may replace it. The capacity need only cover the line and its
   * terminator; pinning it to len + 1 would be more precise than the spec. */
  size_t cap;
  __ESBMC_assume(cap >= len + 1);
  char *buf = malloc(cap);
  if (buf == NULL)
  {
    __esbmc_errno = 12; // ENOMEM
    return -1;
  }

  free(*lineptr);
  *lineptr = buf;
  *n = cap;

  /* Only the last byte may be the delimiter. That it is none of the others is
   * not modelled. */
  buf[len] = '\0';
  return (ssize_t)len;
}

ssize_t getline(char **lineptr, size_t *n, FILE *stream)
{
__ESBMC_HIDE:;
  return getdelim(lineptr, n, '\n', stream);
}

size_t fread(void *ptr, size_t size, size_t nitems, FILE *stream)
{
__ESBMC_HIDE:;
  size_t nread;
  size_t bytes = nread * size;
  size_t i;
  __ESBMC_assume(nread <= nitems);

  for (i = 0; i < bytes; i++)
    ((char *)ptr)[i] = nondet_char();

  return nread;
}

int feof(FILE *stream)
{
__ESBMC_HIDE:;
  // just return nondet
  return nondet_int();
}

int ferror(FILE *stream)
{
__ESBMC_HIDE:;
  if (!__esbmc_stream_error[__ESBMC_POINTER_OBJECT(stream)])
    return 0;
  int error = nondet_int();
  __ESBMC_assume(error != 0);
  return error;
}

void clearerr(FILE *stream)
{
__ESBMC_HIDE:;
  __esbmc_stream_error[__ESBMC_POINTER_OBJECT(stream)] = 0;
}

int fileno(FILE *stream)
{
__ESBMC_HIDE:;
  // just return nondet
  return nondet_int();
}

int fputs(const char *s, FILE *stream)
{
__ESBMC_HIDE:;
  // C17 7.21.7.4p2: s is read up to and including its null character.
  (void)strlen(s);
  // Clear reading state when writing
  __esbmc_currently_reading = 0;

  unsigned char mem = __esbmc_mem_stream[__ESBMC_POINTER_OBJECT(stream)];
  if (mem == __ESBMC_MEM_READ_ONLY || (!mem && nondet_bool()))
  {
    __esbmc_set_stream_error(stream);
    __ESBMC_fail_errno();
    return EOF;
  }

  if (stream != NULL)
  {
    __esbmc_buffer_pending = nondet_uint();
    __ESBMC_assume(__esbmc_buffer_pending > 0);
  }
  int ret = nondet_int();
  __ESBMC_assume(ret >= 0);
  return ret;
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
FILE *popen(const char *command, const char *mode)
{
__ESBMC_HIDE:;
  return fopen(command, mode);
}

/* The exit status of the command is any number. */
int pclose(FILE *stream)
{
__ESBMC_HIDE:;
  return fclose(stream);
}

int getc_unlocked(FILE *stream)
{
__ESBMC_HIDE:;
  return getc(stream);
}

int getchar_unlocked(void)
{
__ESBMC_HIDE:;
  return getchar();
}

int putc_unlocked(int c, FILE *stream)
{
__ESBMC_HIDE:;
  return fputc(c, stream);
}

int putchar_unlocked(int c)
{
__ESBMC_HIDE:;
  return putchar(c);
}

/* The other models do not lock a stream, so no thread waits for one. */
void flockfile(FILE *stream)
{
__ESBMC_HIDE:;
}

int ftrylockfile(FILE *stream)
{
__ESBMC_HIDE:;
  return nondet_int();
}

void funlockfile(FILE *stream)
{
__ESBMC_HIDE:;
}

#  ifdef __APPLE__
int setlinebuf(FILE *stream)
{
__ESBMC_HIDE:;
  return setvbuf(stream, NULL, _IOLBF, 0);
}

void setbuffer(FILE *stream, char *buf, int size)
{
__ESBMC_HIDE:;
}
#  else
void setlinebuf(FILE *stream)
{
__ESBMC_HIDE:;
}

void setbuffer(FILE *__restrict stream, char *__restrict buf, size_t size)
{
__ESBMC_HIDE:;
}

int fgetc_unlocked(FILE *stream)
{
__ESBMC_HIDE:;
  return fgetc(stream);
}

int fputc_unlocked(int c, FILE *stream)
{
__ESBMC_HIDE:;
  return fputc(c, stream);
}

int fflush_unlocked(FILE *stream)
{
__ESBMC_HIDE:;
  return fflush(stream);
}

size_t fread_unlocked(
  void *__restrict ptr,
  size_t size,
  size_t nmemb,
  FILE *__restrict stream)
{
__ESBMC_HIDE:;
  return fread(ptr, size, nmemb, stream);
}

size_t fwrite_unlocked(
  const void *__restrict ptr,
  size_t size,
  size_t nmemb,
  FILE *__restrict stream)
{
__ESBMC_HIDE:;
  return fwrite(ptr, size, nmemb, stream);
}
#  endif
#endif

int fflush(FILE *stream)
{
__ESBMC_HIDE:;
  // Clear pending data when flushing
  __esbmc_buffer_pending = 0;
  int ret = nondet_int();
  if (ret != 0)
  {
    __esbmc_set_stream_error(stream);
    __ESBMC_fail_errno();
  }
  return ret;
}

int fpurge(FILE *stream)
{
__ESBMC_HIDE:;
  // just return nondet
  return nondet_int();
}

/* What a failed system call returns, setting errno. */
static int __ESBMC_io_error(void)
{
__ESBMC_HIDE:;
  __ESBMC_fail_errno();
  return -1;
}

ssize_t read(int fildes, void *buf, size_t nbyte)
{
__ESBMC_HIDE:;
  // A valid read returns 0 at end-of-file or up to nbyte bytes (POSIX read())
  if (fildes >= 0 && buf != NULL && nbyte > 0)
  {
    if (nondet_bool())
      return __ESBMC_io_error();
    ssize_t nread = nondet_long();
    __ESBMC_assume(nread >= 0 && (size_t)nread <= nbyte);

    size_t i;
    for (i = 0; i < nread; i++)
      ((char *)buf)[i] = nondet_char();

    return nread;
  }
  else
  {
    __esbmc_fail_fd(fildes);
    return -1; // error case for invalid parameters
  }
}

/* C17 7.21.7.1p2: an unsigned char converted to an int, or EOF. */
static int __esbmc_read_character(void)
{
__ESBMC_HIDE:;
  return nondet_bool() ? EOF : nondet_uchar();
}

int fgetc(FILE *stream)
{
__ESBMC_HIDE:;
  return __esbmc_read_character();
}

int getc(FILE *stream)
{
__ESBMC_HIDE:;
  return __esbmc_read_character();
}

int getchar()
{
__ESBMC_HIDE:;
  return __esbmc_read_character();
}

int getw(FILE *stream)
{
__ESBMC_HIDE:;
  return nondet_int();
}

int fseek(FILE *stream, long offset, int whence)
{
__ESBMC_HIDE:;
  int result = nondet_int();
  if (result != 0)
    __ESBMC_fail_errno();
  return result;
}

int fseeko(FILE *stream, off_t offset, int whence)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return 0;
  __ESBMC_fail_errno();
  return -1;
}

long ftell(FILE *stream)
{
__ESBMC_HIDE:;
  long position = nondet_long();
  __ESBMC_assume(position >= -1);
  if (position == -1)
    __ESBMC_fail_errno();
  return position;
}

off_t ftello(FILE *stream)
{
__ESBMC_HIDE:;
  return ftell(stream);
}

int fgetpos(FILE *__restrict stream, fpos_t *__restrict pos)
{
__ESBMC_HIDE:;
  int result = nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return result;
  }
  fpos_t any;
  *pos = any;
  return 0;
}

int fsetpos(FILE *stream, const fpos_t *pos)
{
__ESBMC_HIDE:;
  return fseek(stream, 0, SEEK_SET);
}

int setvbuf(
  FILE *__restrict stream,
  char *__restrict buf,
  int mode,
  size_t size)
{
__ESBMC_HIDE:;
  // C17 7.21.5.6p3: nonzero if the mode is none of these.
  if (mode != _IOFBF && mode != _IOLBF && mode != _IONBF)
    return EOF;
  return nondet_bool() ? 0 : EOF;
}

void setbuf(FILE *__restrict stream, char *__restrict buf)
{
__ESBMC_HIDE:;
}

void rewind(FILE *stream)
{
__ESBMC_HIDE:;
  __esbmc_currently_reading = 0; // Reset reading state
  // C17 7.21.9.5p2: the error indicator is cleared as well.
  clearerr(stream);
}

size_t fwrite(const void *ptr, size_t size, size_t nitems, FILE *stream)
{
__ESBMC_HIDE:;
  // C17 7.21.8.2p2: all size * nitems bytes are read; accessing the first and
  // the last one checks the whole range lies within one live object. A
  // product that overflows cannot fit any object.
  size_t bytes;
  if (__builtin_mul_overflow(size, nitems, &bytes))
    bytes = SIZE_MAX;
  if (bytes > 0)
  {
    const unsigned char *p = ptr;
    (void)p[0];
    (void)p[bytes - 1];
  }
  size_t nwrite;
  __ESBMC_assume(nwrite <= nitems);
  return nwrite;
}

int fputs_unlocked(const char *s, FILE *stream)
{
__ESBMC_HIDE:;
  (void)strlen(s);
  // Always set pending data when fputs_unlocked is called with valid parameters
  if (stream != NULL)
  {
    __esbmc_buffer_pending = nondet_uint();
    __ESBMC_assume(__esbmc_buffer_pending > 0);
  }
  return nondet_int();
}

FILE *fmemopen(void *buf, size_t size, const char *mode)
{
__ESBMC_HIDE:;
  __esbmc_buffer_pending = 0; // Initialize to empty buffer
  unsigned char mem = __ESBMC_MEM_WRITABLE;

  // Parse mode to determine stream capabilities and initial reading state
  if (mode != NULL)
  {
    if (mode[0] == 'r' && mode[1] == '\0')
    {
      mem = __ESBMC_MEM_READ_ONLY;
      __esbmc_currently_reading =
        1; // read-only streams are always in read mode
    }
    else
      __esbmc_currently_reading = 0; // other streams start not reading
  }
  else
    __esbmc_currently_reading = 0;

  FILE *f = malloc(sizeof(FILE));
  if (f != NULL)
    __esbmc_mem_stream[__ESBMC_POINTER_OBJECT(f)] = mem;
  else
    __ESBMC_fail_errno();
  return f;
}

size_t __fpending(FILE *stream)
{
__ESBMC_HIDE:;
  return __esbmc_buffer_pending;
}

int ferror_unlocked(FILE *stream)
{
__ESBMC_HIDE:;
  return ferror(stream);
}

int fputc(int c, FILE *stream)
{
__ESBMC_HIDE:;
  if (
    __esbmc_mem_stream[__ESBMC_POINTER_OBJECT(stream)] ==
      __ESBMC_MEM_READ_ONLY ||
    nondet_bool())
  {
    __esbmc_set_stream_error(stream);
    __ESBMC_fail_errno();
    return EOF;
  }
  // C11 7.21.7.3p3: returns the character written, i.e. (unsigned char)c.
  return (unsigned char)c;
}

int putc(int c, FILE *stream)
{
__ESBMC_HIDE:;
  return fputc(c, stream);
}

int ungetc(int c, FILE *stream)
{
__ESBMC_HIDE:;
  // C17 7.21.7.10p3: one character can be pushed back, more may fail.
  if (c == EOF || nondet_bool())
    return EOF;
  return (unsigned char)c;
}

int __freading(FILE *stream)
{
__ESBMC_HIDE:;
  return __esbmc_currently_reading;
}

off_t lseek(int fd, off_t offset, int whence)
{
__ESBMC_HIDE:;
  if (whence != SEEK_SET && whence != SEEK_CUR && whence != SEEK_END)
  {
    __esbmc_errno = 22; // EINVAL - invalid whence
    return -1;
  }

  if (fd < 0)
  {
    __esbmc_errno = 9; // EBADF
    return -1;
  }

  // Check if this is a pipe file descriptor
  if (fd == __esbmc_pipe_fds[0] || fd == __esbmc_pipe_fds[1])
  {
    __esbmc_errno = 29; // ESPIPE
    return -1;
  }

  if (whence == SEEK_SET)
  {
    if (offset < 0)
    {
      __esbmc_errno = 22; // EINVAL - Invalid argument
      return -1;
    }
    return offset; // return the requested offset for valid SEEK_SET
  }

  // The position it is relative to is unknown, so it may fall before the start
  // of the file
  if (offset < 0 && nondet_bool())
  {
    __esbmc_errno = 22; // EINVAL
    return -1;
  }
  off_t new_offset = nondet_long();
  __ESBMC_assume(new_offset >= 0);
  return new_offset;
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
int dup(int fd)
{
__ESBMC_HIDE:;
  if (fd < 0 || nondet_bool())
  {
    __esbmc_fail_fd(fd);
    return -1;
  }
  int copy = nondet_int();
  // The lowest descriptor that is not in use, and FD is.
  __ESBMC_assume(copy >= 0 && copy != fd);
  return copy;
}

int dup2(int fd, int copy)
{
__ESBMC_HIDE:;
  if (fd < 0 || copy < 0 || nondet_bool())
  {
    __esbmc_fail_fd(fd < 0 ? fd : copy);
    return -1;
  }
  return copy;
}
#endif

int open(const char *pathname, int flags, ...)
{
__ESBMC_HIDE:;
  // open returns non-negative fd on success
  if (nondet_bool())
    return __ESBMC_io_error();
  int fd = nondet_int();
  __ESBMC_assume(fd >= 0);
  return fd;
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
int fcntl(int fd, int command, ...)
{
__ESBMC_HIDE:;
  if (fd < 0 || nondet_bool())
  {
    __esbmc_fail_fd(fd);
    return -1;
  }
  va_list arguments;
  va_start(arguments, command);
  int result = nondet_int();
  __ESBMC_assume(result >= 0);
  if (command == F_GETLK)
  {
    struct flock any;
    *va_arg(arguments, struct flock *) = any;
  }
  else if (command == F_DUPFD || command == F_DUPFD_CLOEXEC)
    // The lowest descriptor not in use from the given one on.
    __ESBMC_assume(result >= va_arg(arguments, int) && result != fd);
  else if (command == F_SETFD || command == F_SETFL)
    result = 0;
  va_end(arguments);
  return result;
}
#endif

int remove(const char *pathname)
{
__ESBMC_HIDE:;
  return nondet_bool() ? 0 : __ESBMC_io_error();
}

int rename(const char *oldpath, const char *newpath)
{
__ESBMC_HIDE:;
  return nondet_bool() ? 0 : __ESBMC_io_error();
}

/* Any name that fits in L_tmpnam bytes. */
char *tmpnam(char *str)
{
__ESBMC_HIDE:;
  static char name[L_tmpnam];
  if (nondet_bool())
    return NULL;
  if (!str)
    str = name;
  size_t len = nondet_ulong();
  __ESBMC_assume(len >= 1 && len < L_tmpnam);
  __VERIFIER_nondet_memory(str, len);
  __ESBMC_assume(str[0] != '\0');
  str[len] = '\0';
  return str;
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
static char __esbmc_name_char(void)
{
__ESBMC_HIDE:;
  char c = nondet_char();
  __ESBMC_assume(
    (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'));
  return c;
}

/* POSIX.1-2017 mkstemp: replaces the six X before the last SUFFIX characters of
 * NAME. */
static _Bool __esbmc_fill_name(char *name, int suffix)
{
__ESBMC_HIDE:;
  size_t len = strlen(name);
  char *x = name + len - suffix - 6;
  if (
    suffix < 0 || len < 6 || len - 6 < (size_t)suffix || x[0] != 'X' ||
    x[1] != 'X' || x[2] != 'X' || x[3] != 'X' || x[4] != 'X' || x[5] != 'X')
  {
    __esbmc_errno = 22; // EINVAL
    return 0;
  }
  x[0] = __esbmc_name_char();
  x[1] = __esbmc_name_char();
  x[2] = __esbmc_name_char();
  x[3] = __esbmc_name_char();
  x[4] = __esbmc_name_char();
  x[5] = __esbmc_name_char();
  return 1;
}

int mkstemps(char *name, int suffix)
{
__ESBMC_HIDE:;
  return __esbmc_fill_name(name, suffix) ? open(name, 0) : -1;
}

int mkstemp(char *name)
{
__ESBMC_HIDE:;
  return mkstemps(name, 0);
}

int mkostemp(char *name, int flags)
{
__ESBMC_HIDE:;
  return mkstemps(name, 0);
}

int mkostemps(char *name, int suffix, int flags)
{
__ESBMC_HIDE:;
  return mkstemps(name, suffix);
}

/* On failure, glibc returns an empty name. */
char *mktemp(char *name)
{
__ESBMC_HIDE:;
  if (!__esbmc_fill_name(name, 0) || nondet_bool())
    name[0] = 0;
  return name;
}

char *mkdtemp(char *name)
{
__ESBMC_HIDE:;
  if (!__esbmc_fill_name(name, 0))
    return NULL;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return NULL;
  }
  return name;
}
#endif

ssize_t write(int fd, const void *buf, size_t count)
{
__ESBMC_HIDE:;
  if (fd < 0 || buf == NULL)
  {
    __esbmc_fail_fd(fd);
    return -1; // error case for invalid parameters
  }
  // All count bytes are read; as in fwrite, the first and the last suffice.
  if (count > 0)
  {
    // A larger count would wrap p + count - 1 back into the object.
    __ESBMC_assert(
      count <= PTRDIFF_MAX, "write: count exceeds the size of any object");
    const unsigned char *p = buf;
    (void)p[0];
    (void)p[count - 1];
  }
  // Even a valid write may fail, or write fewer bytes than requested
  if (nondet_bool())
    return __ESBMC_io_error();
  ssize_t written = nondet_long();
  __ESBMC_assume(written >= 0 && (size_t)written <= count);
  return written;
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
/* POSIX.1-2017 pread, pwrite: neither works on a pipe or before the start. */
static _Bool __esbmc_bad_position(int fd, off_t offset)
{
__ESBMC_HIDE:;
  if (offset < 0)
    __esbmc_errno = 22; // EINVAL
  else if (fd >= 0 && (fd == __esbmc_pipe_fds[0] || fd == __esbmc_pipe_fds[1]))
    __esbmc_errno = 29; // ESPIPE
  else
    return 0;
  return 1;
}

ssize_t pread(int fd, void *buf, size_t count, off_t offset)
{
__ESBMC_HIDE:;
  return __esbmc_bad_position(fd, offset) ? -1 : read(fd, buf, count);
}

ssize_t pwrite(int fd, const void *buf, size_t count, off_t offset)
{
__ESBMC_HIDE:;
  return __esbmc_bad_position(fd, offset) ? -1 : write(fd, buf, count);
}
#endif

int close(int fd)
{
__ESBMC_HIDE:;
  int result = nondet_int(); // can succeed (0) or fail (-1)
  if (result != 0)
    __esbmc_fail_fd(fd);
  return result;
}

int *__errno_location(void)
{
__ESBMC_HIDE:;
  return &__esbmc_errno;
}

// macOS/BSD expose errno as (*__error()); model it like __errno_location so
// that errno-setting models work under the Apple/BSD sysroot too.
#if defined(__APPLE__) || defined(__FreeBSD__)
int *__error(void)
{
__ESBMC_HIDE:;
  return &__esbmc_errno;
}
#endif

int pipe(int pipefd[2])
{
__ESBMC_HIDE:;
  // May fail even for valid input, as when no descriptor is free
  if (pipefd != NULL && nondet_bool())
  {
    // Success - assign positive file descriptors for pipes
    pipefd[0] = nondet_int();
    pipefd[1] = nondet_int();
    __ESBMC_assume(pipefd[0] > 2 && pipefd[1] > 2);
    __ESBMC_assume(pipefd[0] != pipefd[1]);
    __esbmc_pipe_fds[0] = pipefd[0];
    __esbmc_pipe_fds[1] = pipefd[1];

    return 0;
  }
  else
  {
    __ESBMC_fail_errno();
    return -1;
  }
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
int pipe2(int pipefd[2], int flags)
{
__ESBMC_HIDE:;
  return pipe(pipefd);
}

int dup3(int fd, int copy, int flags)
{
__ESBMC_HIDE:;
  // Unlike dup2, it does not accept two equal descriptors.
  if (fd == copy)
  {
    __esbmc_errno = 22; // EINVAL
    return -1;
  }
  return dup2(fd, copy);
}
#endif

// Windows-specific errno functions
#if defined(_WIN32) || defined(_MSVC)
int *_errno(void)
{
__ESBMC_HIDE:;
  return &__esbmc_errno;
}

int *__errno(void)
{
__ESBMC_HIDE:;
  return &__esbmc_errno;
}
#endif

// Windows-specific I/O functions
#if defined(_WIN32) || defined(_MSVC)
FILE *__acrt_iob_func(unsigned index)
{
__ESBMC_HIDE:;
  // Windows uses this to get stdin(0), stdout(1), stderr(2)
  static FILE stdin_file, stdout_file, stderr_file;

  if (index == 0)
    return &stdin_file; // stdin
  if (index == 1)
    return &stdout_file; // stdout
  if (index == 2)
    return &stderr_file; // stderr

  return NULL; // invalid index
}
#endif