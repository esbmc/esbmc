#include <stdlib.h>
#include <string.h>

struct s
{
  char *p;
  int n;
};

// The condition of the loop reads through v.p, which leaves its object. Nothing
// else fails.
int main(void)
{
  char *s = malloc(6);
  if (!s)
    return 0;
  memset(s, 1, 6);
  struct s v = {s, 0};
  while (*v.p)
  {
    v.p++;
    v.n++;
  }
  return 0;
}
