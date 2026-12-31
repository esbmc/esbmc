#include <stddef.h>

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
