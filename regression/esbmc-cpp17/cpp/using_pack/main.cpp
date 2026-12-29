#include <cassert>
#include <variant>

template <class... F>
struct Overloaded : F...
{
  using F::operator()...;
};
template <class... F>
Overloaded(F...) -> Overloaded<F...>;

int main()
{
  Overloaded f{[](int x) { return x + 1; }, [](char) { return 0; }};
  std::variant<int, char> v = 4;
  assert(f(1) == 2 && f('a') == 0);
  assert(std::visit(f, v) == 5);
}
