#include <cassert>

int destroyed;

struct T
{
  int v;
  T(int x) : v(x) {}
  ~T() { ++destroyed; }
};

struct L
{
  ~L() { destroyed += 100; }
};

bool first(bool b) { return T(1).v == 1 && b; }
bool second(bool b)
{
  L l;
  return b && T(1).v == 1;
}
bool either(bool b) { return b || T(1).v == 1; }
int arm(bool b) { return b ? T(6).v : T(7).v + T(8).v; }

int main()
{
  assert(first(true));
  assert(destroyed == 1);
  assert(!first(false));
  assert(destroyed == 2);

  destroyed = 0;
  assert(!second(false));
  assert(destroyed == 100);
  assert(second(true));
  assert(destroyed == 201);

  destroyed = 0;
  assert(either(true));
  assert(destroyed == 0);
  assert(either(false));
  assert(destroyed == 1);

  destroyed = 0;
  assert(arm(true) == 6);
  assert(destroyed == 1);
  assert(arm(false) == 15);
  assert(destroyed == 3);
}
