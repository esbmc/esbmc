#include <assert.h>
typedef __complex__ float cf;
struct x
{
  char c;
  cf f;
};
void f2(struct x *p)
{
  assert(__real__ p->f == 1 && __imag__ p->f == 2);
  p->f = 3.0f + 4.0fi;
}
int main(void)
{
  struct x s;
  s.f = 1.0f + 2.0fi;
  s.c = 42;
  f2(&s);
  assert(__real__ s.f == 3 && __imag__ s.f == 4 && s.c == 42);
  return 0;
}
