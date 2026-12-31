#include <cassert>

int copies = 0;

struct Element
{
  int v;
  Element() : v(0)
  {
  }
  Element(const Element &o) : v(o.v)
  {
    ++copies;
  }
};

struct Holder
{
  Element row[3];
  Element grid[2][2];
};

int main()
{
  Holder a;
  a.row[2].v = 5;
  a.grid[1][0].v = 7;

  Holder b(a);
  assert(copies == 7);
  assert(b.row[2].v == 5 && b.row[0].v == 0);
  assert(b.grid[1][0].v == 7 && b.grid[0][1].v == 0);

  b.row[2].v = 6;
  assert(a.row[2].v == 5);
}
