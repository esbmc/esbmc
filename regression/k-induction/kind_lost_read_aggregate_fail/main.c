#include <stdlib.h>

struct s
{
  int x, y;
};

// The read copies a struct.
int main(void)
{
  struct s *p = malloc(3 * sizeof(*p)), *q = malloc(3 * sizeof(*q)), z;
  if (!p || !q)
    return 0;
  for (int i = 0; i < 9; i++)
  {
    z = *p;
    struct s *t = p + 1;
    p = q;
    q = t;
  }
  return 0;
}
