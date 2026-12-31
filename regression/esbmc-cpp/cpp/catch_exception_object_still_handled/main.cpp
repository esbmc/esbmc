#include <cassert>

struct E
{
  int *p;
  E() : p(new int(1))
  {
  }
  E(const E &o) : p(new int(*o.p))
  {
  }
  ~E()
  {
    delete p;
  }
};

struct Local
{
  ~Local()
  {
  }
};

void rethrow()
{
  throw;
}

int leave_nested_handler()
{
  try
  {
    throw E();
  }
  catch (E &)
  {
    try
    {
      throw 1;
    }
    catch (int)
    {
      return 1;
    }
  }
  return 0;
}

int main()
{
  // A handler nested in another one for the same object leaves it alive.
  try
  {
    throw E();
  }
  catch (E &e)
  {
    try
    {
      throw;
    }
    catch (E &)
    {
    }
    assert(*e.p == 1);
  }

  // So does a rethrow from a callee.
  try
  {
    try
    {
      throw E();
    }
    catch (E &)
    {
      Local l;
      rethrow();
    }
  }
  catch (E &e)
  {
    assert(*e.p == 1);
  }

  assert(leave_nested_handler() == 1);
  return 0;
}
