/* A write through a union would lose the pointee (#12813), so it is refused. */
#include <assert.h>

struct wrapper
{
  int *a;
};
struct wrapped_union
{
  union
  {
    int *a;
    unsigned long l;
  } u;
};

int main()
{
  int x = 1, y = 2, z = 3;
  int *ps[2] = {&x, &y};
  _Bool c;
  struct wrapper k = *(struct wrapper *)&ps[c];
  assert(*k.a != 3);
  struct wrapped_union v;
  v.u.a = &z;
  *(struct wrapped_union *)&ps[c] = v;
  *ps[c] = 6;
  assert(z == 3);
}
