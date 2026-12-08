#include <cassert>

int dtors = 0;
int order = 0;

struct D
{
  int id;
  explicit D(int i) : id(i)
  {
  }
  ~D()
  {
    order = order * 10 + id;
    dtors++;
  }
};

struct Caught
{
};
struct Other
{
};

void thrower()
{
  throw Other();
}

// The try in f takes nothing, so `outer` is destroyed on the way out.
void f()
{
  D outer(2);
  try
  {
    D inner(1);
    thrower();
  }
  catch (Caught &)
  {
  }
}

int main()
{
  try
  {
    D a(4);
    try
    {
      D b(3);
      f();
    }
    catch (Caught &)
    {
    }
  }
  catch (Other &)
  {
    // b, then inner's frame: inner, outer, then b, a
    assert(dtors == 3);
    assert(order == 1234);
  }
  return 0;
}
