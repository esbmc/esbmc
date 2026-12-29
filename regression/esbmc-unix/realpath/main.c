#include <assert.h>
#include <stdlib.h>
char *realpath(const char *, char *);
int main(void)
{
  char *p = realpath("a", NULL);
  if (p)
    assert(p[0] == '/');
  free(p);
  char buffer[4096];
  p = realpath("a", buffer);
  assert(p == NULL || (p == buffer && buffer[0] == '/'));
  assert(realpath(NULL, NULL) == NULL);
}
