// #11168: an alternative without a default constructor must be usable.
#include <variant>
#include <cassert>

struct NoDefault
{
  int v;
  explicit NoDefault(int x) : v(x)
  {
  }
};

int main()
{
  std::variant<int, NoDefault> v = 1;
  assert(v.index() == 0);
  v = NoDefault(5);
  assert(v.index() == 1);
  assert(std::get<NoDefault>(v).v == 5);
  std::variant<int, NoDefault> w = v;
  assert(w.index() == 1 && std::get<1>(w).v == 5);
  return 0;
}
