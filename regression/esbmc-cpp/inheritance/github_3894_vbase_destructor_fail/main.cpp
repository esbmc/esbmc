// esbmc/esbmc#3894: (fails) the shared virtual base's destructor runs on the
// shared storage, not on the start of the most-derived object.
#include <cassert>

int destroyed = 0;

struct V
{
  int v = 1;
  ~V()
  {
    destroyed += v;
  }
};
struct B : virtual V
{
  int b = 2;
};
struct C : virtual V
{
  int c = 3;
};
struct D : B, C
{
  ~D()
  {
  }
};

int main()
{
  {
    D d;
    d.v = 10;
  }
  assert(destroyed < 10);
  return 0;
}
