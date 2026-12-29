#include <assert.h>

#pragma pack(push, 2)
struct s
{
  int a;
  short b;
};
#pragma pack(pop)

int main(void)
{
  struct s v = {1, 2}, *p = &v;
  p->a = 4;
  assert(v.a == 1);
}
