#include <assert.h>

struct _IO_FILE
{
  int _flags;
};
extern struct _IO_FILE *stdin;

int main(void)
{
  /* The program does not know what the stream holds. */
  assert(stdin->_flags == 0);
  return 0;
}
