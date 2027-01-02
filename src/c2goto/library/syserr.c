#include <stddef.h>

void __VERIFIER_nondet_memory(void *mem, size_t size);

// Linux error numbers end at EHWPOISON. glibc's messages for them fit in 64
// bytes in the C locale; longer translations are not modelled.
#define LAST_ERRNUM 133
#define LISTED_MESSAGE_SIZE 64

// Callers size a buffer with one call and copy from a second one, so each error
// keeps its message.
__attribute__((annotate("__ESBMC_inf_size"))) static char *error_messages[1];

// C11 7.24.6.2 leaves the text to the locale and does not limit its length.
char *strerror(int errnum)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  char *message = error_messages[(unsigned)errnum];
  if (message == NULL)
  {
    size_t size;
    __ESBMC_assume(size >= 1);
    __ESBMC_assume(
      errnum < 0 || errnum > LAST_ERRNUM || size <= LISTED_MESSAGE_SIZE);
    message = (char *)__ESBMC_alloca(size);
    // A write here would be reported as a race with a thread that reads the
    // message after the atomic section.
    __ESBMC_assume(message[size - 1] == '\0');
    error_messages[(unsigned)errnum] = message;
  }
  __ESBMC_atomic_end();

  return message;
}

/* Stores some text that fits into SIZE bytes. */
static void __esbmc_store_message(char *buf, size_t size)
{
__ESBMC_HIDE:;
  if (size == 0)
    return;
  __VERIFIER_nondet_memory(buf, size);
  size_t end;
  __ESBMC_assume(end < size);
  buf[end] = '\0';
}

/* The version that _GNU_SOURCE selects need not use BUF. */
char *strerror_r(int errnum, char *buf, size_t size)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return strerror(errnum);
  __esbmc_store_message(buf, size);
  return buf;
}

/* POSIX's strerror_r, by the name that glibc gives it. The result is 0 or an
 * error number, for an unknown ERRNUM or a text that was cut. */
int __xpg_strerror_r(int errnum, char *buf, size_t size)
{
__ESBMC_HIDE:;
  __esbmc_store_message(buf, size);
  int error = nondet_int();
  __ESBMC_assume(error >= 0);
  return error;
}

void error(int status, int errnum, const char *format, ...)
{
__ESBMC_HIDE:;
  // Print error message (modeled as no-op for verification)
  // If status is non-zero, the function would normally exit
  if (status != 0)
  {
    // Terminate execution path for verification
    __ESBMC_assume(0);
  }
}
