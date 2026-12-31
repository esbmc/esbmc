#include <assert.h>

union __attribute__((packed)) U
{
  int i;
  char c[5];
};

int main(void)
{
  // The union has alignment 1, and the compiler knows that about its members
  union U a[2] = {0}, *p = &a[1];
  p->i = 7;
  union U b = *p;
  b.i++;
  *p = b;
  assert(p->i == 8);

  char buf[8] = {0};
  p = (union U *)(buf + 1);
  p->i = 9;
  assert(p->i == 9 && buf[0] == 0);
}
