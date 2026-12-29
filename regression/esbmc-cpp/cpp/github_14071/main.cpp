#include <cassert>

int alive, destroyed;

struct T
{
  int v;
  T(int x) : v(x)
  {
    ++alive;
  }
  ~T()
  {
    --alive;
    ++destroyed;
  }
};

bool left(bool b)
{
  return T(1).v == 1 && b;
}

bool right(bool b)
{
  return b && T(1).v == 1;
}

bool nested(bool b)
{
  T local(1);
  return (b && T(1).v == 1) || T(2).v == local.v;
}

int select(bool b)
{
  return b ? T(1).v : 3;
}

int main()
{
  assert(left(true) && destroyed == 1);
  assert(right(true) && destroyed == 2);
  assert(!right(false) && destroyed == 2);
  assert(nested(true) && destroyed == 4);
  assert(!nested(false) && destroyed == 6);
  assert(select(true) == 1 && destroyed == 7);
  assert(select(false) == 3 && destroyed == 7);
  assert(alive == 0);
}
