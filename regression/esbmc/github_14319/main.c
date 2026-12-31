#include <assert.h>

union u
{
  char *p;
};

int main(void)
{
  char a[4];
  union u x = {a};
  x.p[1] = 1;
  assert(a[1] == 1);
  return 0;
}
