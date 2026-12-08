#include <assert.h>

static struct
{
  unsigned cfg;
  unsigned data;
} state = {.data = 1};

static unsigned *const header = &state.data;
unsigned nondet_uint(void);

static void clear(unsigned *p)
{
  *p = 0;
}

static void store(unsigned *p)
{
  *p = 1;
}

int main(void)
{
  static unsigned *destination;
  destination = header;
  clear(destination);
  assert(state.data == 0);
  unsigned n = nondet_uint();
  for (unsigned i = 0; i < n; ++i)
  {
    if (i == 0)
    {
      unsigned *p = &state.cfg;
      if (nondet_uint())
        goto write;
      p = header;
    write:
      store(p);
    }
    if (i == 3)
      assert(state.cfg == 0);
  }
}
