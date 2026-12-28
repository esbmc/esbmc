#include <assert.h>
typedef __complex__ float cf;
struct x
{
  char c;
  cf f;
};
void f2(struct x *p)
{
  assert(__imag__ p->f == 1);
}
int main(void)
{
  struct x s;
  s.f = 1.0f + 2.0fi;
  s.c = 42;
  f2(&s);
  return 0;
}
