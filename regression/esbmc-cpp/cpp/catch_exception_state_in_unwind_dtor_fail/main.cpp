#include <cassert>

struct E
{
  ~E()
  {
    try
    {
      throw 1;
    }
    catch (int)
    {
    }
  }
};

struct F
{
};

void g()
{
  throw F();
}

int main()
{
  bool reached = false;
  try
  {
    try
    {
      throw E();
    }
    catch (E &)
    {
      g();
    }
  }
  catch (F &)
  {
    reached = true;
  }
  catch (int)
  {
  }
  // ~E's own throw and catch run while F propagates.
  assert(!reached);
  return 0;
}
