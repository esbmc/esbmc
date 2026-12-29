#include <assert.h>

struct inner
{
  int x;
};

#pragma pack(push, 2)
struct s
{
  int a;
  short b;
  struct inner c;
  int d[2];
};

union u
{
  int a;
  short b;
};
#pragma pack(pop)

int main(void)
{
  // The struct is 2-aligned only, and the compiler knows that about its members
  struct s v = {1, 2, {3}, {4, 5}}, *p = &v;
  p->a += 5;
  p->c.x = p->a;
  p->d[1]++;
  assert(v.a == 6 && v.c.x == 6 && v.d[1] == 6);

  union u w = {0}, *q = &w;
  q->a = 7;
  assert(w.a == 7);
}
