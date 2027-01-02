#include <stdlib.h>
#include <string.h>

// Each pointer leaves its object after six iterations. The havoc of the loop
// leaves p without a target, so the step checks no bounds at the read.
int main(void)
{
  char *p = malloc(3), *q = malloc(3);
  if (!p || !q)
    return 0;
  memset(p, 1, 3);
  memset(q, 1, 3);
  for (int i = 0; i < 9; i++)
  {
    char c = *p;
    char *t = p + 1;
    p = q;
    q = t;
  }
  return 0;
}
