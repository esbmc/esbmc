#include <assert.h>
#include <setjmp.h>

static jmp_buf env;
static volatile int *keep;

static void leave(void)
{
  int own = 5;
  keep = own == 5 ? keep : &own;
  longjmp(env, 1);
}

int main(void)
{
  volatile int before = 3;
  {
    volatile int around = 4;
    if (setjmp(env))
    {
      // Declared after the setjmp, but in its block: still alive.
      assert(*keep == 7);
      keep = &around;
      assert(*keep == 4);
      keep = &before;
      assert(*keep == 3);
      return 0;
    }
    volatile int after = 7;
    keep = &after;
    {
      int inner = 1;
      if (inner)
        leave();
    }
  }
  assert(0);
  return 0;
}
