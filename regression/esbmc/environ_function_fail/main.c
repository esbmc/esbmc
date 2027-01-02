#include <assert.h>

extern char **environ;

void f(void)
{
  if (environ[0])
    assert(environ[0][0] != 'P');
}
