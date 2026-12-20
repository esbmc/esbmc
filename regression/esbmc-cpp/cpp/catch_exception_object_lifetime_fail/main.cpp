#include <cassert>

int dtors;

struct B
{
  ~B()
  {
    ++dtors;
  }
};

int main()
{
  try
  {
    try
    {
      throw B();
    }
    catch (B &)
    {
      throw;
    }
  }
  catch (const B &)
  {
    // `throw;` keeps the exception object alive.
    assert(dtors == 1);
  }
  return 0;
}
