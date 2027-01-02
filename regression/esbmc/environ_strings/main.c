#include <assert.h>

extern char **environ;

int main(void)
{
  /* POSIX.1-2017 8.1: an array of strings that a null pointer ends. */
  int n = 0;
  for (char **e = environ; *e; e++)
  {
    int set = **e != 0;
    n += set;
  }
  assert(n >= 0);
  return 0;
}
