#include <cassert>
#include <compare>

struct Base
{
  int id;
  auto operator<=>(const Base &) const = default;
};

template <class T>
struct Entry : Base
{
  T value;
  auto operator<=>(const Entry &) const = default;
};

int main()
{
  Base a{1}, b{2};
  assert(a == a && !(a == b) && a != b);

  Entry<int> c{{1}, 2}, d{{1}, 3};
  assert(c == c && c != d && c < d);
}
