/* A branch says which function an unknown pointer holds, so the call runs it. */
#include <assert.h>

typedef int (*F)(int);
F nd(void);
struct handler
{
  F run;
};
struct handler get(void);

static int calls;

static int twice(int n)
{
  ++calls;
  return 2 * n;
}

static int next(int n)
{
  ++calls;
  return n + 1;
}

static int unused(int n)
{
  assert(0);
  return n;
}

int main(void)
{
  F a = nd();
  if (a == twice)
    assert(a(4) == 8 && calls == 1);

  struct handler b = get();
  calls = 0;
  if (b.run == twice || b.run == next)
  {
    int r = b.run(4);
    assert((r == 8 || r == 5) && calls == 1);
  }
  return 0;
}
