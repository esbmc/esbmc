#include <cassert>
#include <utility>

struct Overloaded
{
  int f()
  {
    return 1;
  }
  int f() const
  {
    return 2;
  }
};

struct MayThrow
{
  int v;
  MayThrow(int x) : v(x)
  {
  }
  MayThrow(const MayThrow &o) : v(o.v)
  {
  }
  MayThrow(MayThrow &&o) : v(o.v)
  {
    o.v = 0;
  }
};

int main()
{
  int a = 1;
  const int &r = std::as_const(a);
  a = 4;
  assert(&r == &a && r == 4);

  Overloaded o;
  assert(o.f() == 1 && std::as_const(o).f() == 2);

  MayThrow m(3);
  MayThrow copy(std::move_if_noexcept(m));
  assert(copy.v == 3 && m.v == 3);
}
