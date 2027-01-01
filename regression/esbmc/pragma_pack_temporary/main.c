#include <assert.h>

#pragma pack(push, 2)
struct s
{
  int a[2];
  short b;
};
union u
{
  int a[2];
  short b;
};
#pragma pack(pop)

struct s f(void)
{
  struct s v = {{1, 2}, 3};
  return v;
}

union u g(void)
{
  union u v = {{4, 5}};
  return v;
}

short get(const short *p)
{
  return *p;
}

int main(void)
{
  // A temporary is only 2-aligned, which its members and a short allow
  assert(f().a[1] == 2 && g().a[1] == 5);
  assert(get((const short *)f().a) == 1);
  assert(get((const short *)g().a) == 4);
}
