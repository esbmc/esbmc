#include <assert.h>

int (*fp)(void);

// No function reaches fp, so its result is nondeterministic. The step has to
// havoc y, or z is still 0 one iteration later.
int main(void)
{
  int y = 0, z = 0;
  for (int i = 0; i < 5; i++)
  {
    if (i == 4)
      assert(z == 0);
    z = y;
    y = fp();
  }
}
