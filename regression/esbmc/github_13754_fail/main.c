#include <setjmp.h>

static jmp_buf env;
static int *keep;

int main(void)
{
  if (setjmp(env))
    return *keep - 1;
  {
    int left = 1;
    keep = &left;
    longjmp(env, 1);
  }
}
