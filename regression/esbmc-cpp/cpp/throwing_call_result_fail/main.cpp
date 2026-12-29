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

Counted make()
{
  throw 1;
}

int main()
{
  try
  {
    make();
  }
  catch (int)
  {
  }
  assert(alive != 0);
}
