#include <assert.h>

struct A
{
  int x;
};
struct B
{
  int x;
};

int main()
{
  struct A a = {5};
  struct B *b;
  *(struct A **)&b = &a;
  assert(b->x == 6);
}
