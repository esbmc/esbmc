#include <cassert>
#include <string>

struct Element
{
  int v;
  Element() : v(0)
  {
  }
  Element(const Element &o) : v(o.v + 10)
  {
  }
};

struct Names
{
  std::string s[2];
};

int main()
{
  Element e[2];
  e[1].v = 4;

  auto captured = [e] { return e[1].v; };
  assert(captured() == 14);

  auto [first, second] = e;
  assert(first.v == 10 && second.v == 14);

  Names a;
  a.s[1] = "ab";
  Names b(a);
  assert(b.s[1] == "ab");
}
