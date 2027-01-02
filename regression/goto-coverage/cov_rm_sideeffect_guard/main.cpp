#include <cassert>

struct Counter
{
  int n = 0;
  int next() { return ++n; }
};

int main()
{
  Counter c;
  if (c.next() > 0)
    c.next();
  assert(c.next() == 3);
  return 0;
}
