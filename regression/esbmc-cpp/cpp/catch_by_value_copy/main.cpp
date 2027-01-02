#include <cassert>

int ctors, dtors;

struct C
{
  int v;
  C(int v) : v(v)
  {
    ++ctors;
  }
  C(const C &o) : v(o.v)
  {
    ++ctors;
  }
  ~C()
  {
    ++dtors;
  }
};

int main()
{
  try
  {
    throw C(1);
  }
  catch (C c)
  {
    assert(c.v == 1);
    assert(dtors == 0);
  }
  assert(ctors == 2);
  assert(dtors == 2);
  return 0;
}
