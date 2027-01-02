#include <assert.h>

struct _IO_FILE
{
  int _flags;
  char *_IO_read_ptr, *_IO_read_end;
  char *_IO_save_base, *_IO_save_end;
};
extern struct _IO_FILE *stdin;

int main(void)
{
  /* Input may be waiting in the buffer. */
  assert(stdin->_IO_read_end == stdin->_IO_read_ptr);
  return 0;
}
