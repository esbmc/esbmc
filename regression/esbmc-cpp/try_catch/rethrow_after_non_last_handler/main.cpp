#include <cassert>

struct A
{
  int v;
};

struct B
{
};

struct C
{
};

int main()
{
  try
  {
    throw A{1};
  }
  catch (A &)
  {
    // B's handler is not the last one, so it leaves by a jump.
    try
    {
      throw B();
    }
    catch (B &)
    {
    }
    catch (C &)
    {
    }
    try
    {
      throw;
    }
    catch (A &a)
    {
      assert(a.v == 1);
    }
  }
  return 0;
}
