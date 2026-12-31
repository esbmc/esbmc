#include <cassert>

union u
{
  char *p;
  long l;
};

int main()
{
  char a[4];
  union u x(a);
  x.p[1] = 1;
  assert(a[1] == 1);
}
