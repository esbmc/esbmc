#include <assert.h>

typedef struct _IO_FILE FILE;
extern FILE *stdin;
extern FILE *stdout;
int fflush(FILE *stream);

int main(void)
{
  assert(stdin && stdout);
  assert(stdin != stdout);
  fflush(stdout);
  return 0;
}
