// esbmc/esbmc#3894: (fails) zeroed storage that no constructor ran on has a
// null virtual base pointer; access must fall back to the storage in the
// object.
#include <cassert>
#include <cstdlib>

struct V
{
  int v;
};
struct B : virtual V
{
  int b;
};
struct C : virtual V
{
  int c;
};
struct D : B, C
{
};

int main()
{
  D *g = static_cast<D *>(calloc(1, sizeof(D)));
  assert(g != nullptr);
  g->v = 3;
  g->c = 4;
  assert(g->v == 3);
  assert(g->c == 4);
  assert(g->b == 0 && g->v == 4);
  free(g);
  return 0;
}
