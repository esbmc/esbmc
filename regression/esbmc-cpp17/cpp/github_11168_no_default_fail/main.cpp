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
  std::variant<int, NoDefault> v = NoDefault(5);
  assert(std::get<NoDefault>(v).v == 6);
  return 0;
}
