/* `nd` may return `h`, and then the call runs it. */
#include <assert.h>

typedef void (*F)(void);
F nd(void);

void h(void)
{
  assert(0);
}

int main(void)
{
  F a = nd();
  if (a == h)
    a();
}
