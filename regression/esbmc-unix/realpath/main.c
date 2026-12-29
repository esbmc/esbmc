#include <assert.h>
#include <limits.h>
#include <stdlib.h>
char *realpath(const char *, char *);
int main(void)
{
  char *p = realpath("a", NULL);
  if (p)
    assert(p[0] == '/');
  free(p);
  char buffer[PATH_MAX];
  p = realpath("a", buffer);
  assert(p == NULL || (p == buffer && buffer[0] == '/'));
  char large[2 * PATH_MAX];
  large[PATH_MAX] = 'x';
  p = realpath("a", large);
  assert(p == NULL || (p == large && large[0] == '/'));
  assert(large[PATH_MAX] == 'x');
  assert(realpath(NULL, NULL) == NULL);
}
