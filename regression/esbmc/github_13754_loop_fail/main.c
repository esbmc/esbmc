#include <setjmp.h>

static jmp_buf env;
static int *last;

static void leave(void)
{
  longjmp(env, 1);
}

int main(void)
{
  if (setjmp(env))
    return *last;
  for (int i = 0; i < 3; i++)
  {
    int left = i;
    if (i == 2)
    {
      last = &left;
      leave();
    }
  }
  return 0;
}
