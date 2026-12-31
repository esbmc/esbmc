#include <cassert>

int dtors;

struct D
{
  ~D()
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
      throw D();
    }
    catch (D &)
    {
      // The new exception escapes this handler, which ends D's lifetime.
      try
      {
        throw 1;
      }
      catch (char)
      {
      }
    }
  }
  catch (int)
  {
    assert(dtors == 1);
  }
  assert(dtors == 1);
  return 0;
}
