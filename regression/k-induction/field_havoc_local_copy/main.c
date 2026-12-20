#include <assert.h>

struct state
{
  unsigned cfg;
  unsigned data;
};

static struct state state;
static struct state *const root = &state;
unsigned nondet_uint(void);

static void store(struct state *p)
{
  for (unsigned j = 0; j < nondet_uint(); ++j)
    p->data = j;
}

int main(void)
{
  unsigned n = nondet_uint();
  for (unsigned i = 0; i < n; ++i)
  {
    struct state *p = root;
    store(p);
    assert(state.cfg == 0);
  }
}
