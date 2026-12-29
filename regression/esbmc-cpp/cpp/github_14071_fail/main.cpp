#include <cassert>

int destroyed;

struct T
{
  int v;
  T(int x) : v(x)
  {
  }
  ~T()
  {
    ++destroyed;
  }
};

bool f(bool b)
{
  return T(1).v == 1 && b;
}

int main()
{
  f(true);
  assert(destroyed == 0);
}
