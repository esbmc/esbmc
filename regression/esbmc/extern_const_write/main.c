#include <assert.h>
extern int *const g;
int x;
int main(void)
{
  *(int **)&g = &x;
  *g = 5;
  assert(x == 5);
  return 0;
}
