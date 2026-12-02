// #11168: an alternative without copy assignment must be usable.
#include <variant>
#include <cassert>

struct MoveOnly
{
  int w = 7;
  MoveOnly() = default;
  MoveOnly(const MoveOnly &) = delete;
  MoveOnly(MoveOnly &&) = default;
};

std::variant<MoveOnly, int> make(bool b)
{
  if (b)
    return 1;
  return MoveOnly{};
}

int main()
{
  std::variant<MoveOnly, int> a = make(true);
  assert(a.index() == 1);
  assert(std::get<int>(a) == 1);
  std::variant<MoveOnly, int> b = make(false);
  assert(b.index() == 0);
  assert(std::get<MoveOnly>(b).w == 7);
  return 0;
}
