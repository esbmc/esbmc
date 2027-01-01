#include <assert.h>

int (*fp)(void);
int g;

void set(void)
{
  g = fp();
}

// As kind_indirect_call_result_fail, with the result stored by a callee.
int main(void)
{
  int z = 0;
  for (int i = 0; i < 5; i++)
  {
    if (i == 4)
      assert(z == 0);
    z = g;
    set();
  }
}
