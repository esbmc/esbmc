// Issue #12702: a literal in an unbraced body is usable inside that body.
#include <assert.h>

int main(void)
{
  int sum = 0;
  int c = 1;
  if (c)
    sum += *(int *)&(int){7};
  else
    sum = -1;
  for (int i = 0; i < 3; i++)
    sum += *&(int){i};
  int j = 0;
  while (j < 2)
    sum += *&(int){j++};
  assert(sum == 11);
  return 0;
}
