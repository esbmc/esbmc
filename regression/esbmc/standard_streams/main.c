#include <assert.h>

struct _IO_FILE
{
  int _flags;
};
extern struct _IO_FILE *stdin;
extern struct _IO_FILE *stdout;
extern struct _IO_FILE *stderr;

int main(void)
{
  /* C17 7.21.1p3: each stream points to an object of its own. */
  stdin->_flags = 1;
  stdout->_flags = 2;
  stderr->_flags = 3;
  assert(stdin->_flags == 1);
  assert(stdout->_flags == 2);
  return 0;
}
