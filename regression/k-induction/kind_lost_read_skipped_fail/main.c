#include <assert.h>

union u
{
  char *p;
  long x;
};
char a[6];

// Every read is in bounds, and the last ones are skipped. What the step assumes
// of the earlier reads must leave it i == 7.
int main(void)
{
  union u v;
  v.p = a;
  for (int i = 0; i < 9; i++)
  {
    char c = 0;
    if (i < 7)
      c = *v.p;
    v.x += i % 2 ? -1 : 1;
    assert(i != 7);
  }
  return 0;
}
