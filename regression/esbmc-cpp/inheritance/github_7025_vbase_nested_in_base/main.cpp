// esbmc/esbmc#7025 residual: Mid is a non-first base with a base of its own,
// and the upcast to Mid must reach Mid's members.
#include <cassert>

struct V
{
  int v;
};
struct Base0
{
  int x;
};
struct Mid : Base0
{
  int m;
  void set(int k)
  {
    m = k;
  }
};
struct Vb : virtual V
{
  int q;
};
struct D : Vb, Mid
{
};

int main()
{
  D d;
  Mid *pm = &d;
  pm->set(7);
  assert(d.m == 7);
  return 0;
}
