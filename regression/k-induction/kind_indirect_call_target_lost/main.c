#include <assert.h>

int calls;

void h(void)
{
  calls++;
}

int main(void)
{
  void (*a)(void) = h, (*b)(void) = h;
  for (int i = 0; i < 6; i++)
  {
    void (*t)(void) = a;
    a = b;
    b = t;
  }
  a();
  assert(calls == 1);
}
