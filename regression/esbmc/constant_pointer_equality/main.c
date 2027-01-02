#include <assert.h>

/* A threaded interpreter: GCC label addresses are pointers made from
 * constants, so each goto has one target. */
static int run(const int *p)
{
  static void *labels[] = {&&inc, &&dbl, &&end};
  int x = 1;
  goto *labels[*p];
inc:
  x++;
  p++;
  goto *labels[*p];
dbl:
  x *= 2;
  p++;
  goto *labels[*p];
end:
  return x;
}

int main(void)
{
  int program[] = {0, 1, 1, 0, 0, 1, 0, 1, 2};
  assert(run(program) == 42);
  return 0;
}
