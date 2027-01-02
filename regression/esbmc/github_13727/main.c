// #13727: a range designator's value runs once and every element gets it.
#include <assert.h>

int nondet_int(void);
int calls;

int next(void)
{
  ++calls;
  return nondet_int();
}

struct pair
{
  int a, b;
};

int main(void)
{
  int v[4] = {[0 ... 3] = next()};
  assert(calls == 1);
  assert(v[0] == v[1] && v[1] == v[2] && v[2] == v[3]);

  // Each element is a list of its own, but its first member shares the node.
  struct pair p[2] = {[0 ... 1] = {next(), 7}};
  assert(calls == 2);
  assert(p[0].a == p[1].a && p[1].b == 7);
  return 0;
}
