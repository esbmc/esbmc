#include <cassert>

int ctors, dtors;

struct B
{
  B()
  {
    ++ctors;
  }
  B(const B &)
  {
    ++ctors;
  }
  virtual ~B()
  {
    ++dtors;
  }
};

struct D : B
{
  D()
  {
  }
  D(const D &o) : B(o)
  {
  }
};

int leave_by_return()
{
  try
  {
    throw B();
  }
  catch (B b)
  {
    return 1;
  }
  return 0;
}

int main()
{
  // A reference catch destroys the exception object when the handler exits.
  try
  {
    throw B();
  }
  catch (const B &)
  {
    assert(dtors == 0);
  }
  assert(ctors == 1 && dtors == 1);

  // `throw;` keeps it alive for the next handler.
  ctors = dtors = 0;
  try
  {
    try
    {
      throw B();
    }
    catch (B b)
    {
      throw;
    }
  }
  catch (const B &)
  {
    assert(ctors == 2 && dtors == 1);
  }
  assert(dtors == 2);

  // A base caught by value copies the base subobject and destroys the derived
  // exception object.
  ctors = dtors = 0;
  try
  {
    throw D();
  }
  catch (B b)
  {
    assert(ctors == 2);
  }
  assert(dtors == 2);

  ctors = dtors = 0;
  assert(leave_by_return() == 1);
  assert(ctors == 2 && dtors == 2);
  return 0;
}
