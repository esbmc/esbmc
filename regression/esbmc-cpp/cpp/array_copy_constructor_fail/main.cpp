#include <cassert>

struct Element
{
  int v;
  Element() : v(0)
  {
  }
  Element(const Element &o) : v(o.v + 1)
  {
  }
};

struct Holder
{
  Element row[2];
};

int main()
{
  Holder a;
  Holder b(a);
  assert(b.row[1].v == 0);
}
