#include <assert.h>

extern char **environ;

int main(void)
{
  /* The program does not know whether a variable is set. */
  assert(environ[0] == 0);
  return 0;
}
