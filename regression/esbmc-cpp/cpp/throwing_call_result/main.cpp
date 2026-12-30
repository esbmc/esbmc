#include <cassert>

int alive = 0;

struct Counted
{
  int value;

  explicit Counted(int v) : value(v)
  {
    ++alive;
  }
  Counted(const Counted &other) : value(other.value)
  {
    ++alive;
  }
  ~Counted()
  {
    --alive;
  }
};

int fail()
{
  throw 1;
}

Counted make(bool ok)
{
  if (!ok)
    fail();
  return Counted(7);
}

int sum(const Counted &a, const Counted &b)
{
  return a.value + b.value;
}

int main()
{
  int caught = 0;
  // The result of a call that throws was never created, and neither was an
  // object whose argument throws.
  try
  {
    make(false);
  }
  catch (int)
  {
    ++caught;
  }
  assert(alive == 0);
  try
  {
    sum(make(true), make(false));
  }
  catch (int)
  {
    ++caught;
  }
  assert(alive == 0);
  try
  {
    sum(Counted(1), Counted(fail()));
  }
  catch (int)
  {
    ++caught;
  }
  assert(alive == 0 && caught == 3);
}
