#include <assert.h>

static int calls;

static int next(void)
{
  return ++calls;
}

static int by_call(void)
{
  static void *labels[] = {&&zero, &&one, &&two};
  goto *labels[next()];
zero:
  return 0;
one:
  return calls;
two:
  return 2;
}

int main(void)
{
  static void *labels[] = {&&zero, &&one, &&two};
  int i = 1;
  goto *labels[i++];
zero:
  assert(0);
one:
  assert(i == 2 && by_call() == 1);
  return 0;
two:
  assert(0);
  return 0;
}
