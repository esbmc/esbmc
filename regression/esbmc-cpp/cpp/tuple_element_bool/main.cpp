#include <cassert>
#include <tuple>
int nondet_int();
struct Flag
{
  bool set;
  explicit operator bool() const
  {
    return set;
  }
};
struct Key
{
  int v;
};
Flag operator==(const Key &a, const Key &b)
{
  return Flag{a.v == b.v};
}
Flag operator<(const Key &a, const Key &b)
{
  return Flag{a.v < b.v};
}
struct Base
{
  int value;
  Base() : value(7)
  {
  }
};
struct Entry : Base, std::tuple<Key>
{
  Entry(int k) : std::tuple<Key>(Key{k})
  {
  }
  int get_value() const
  {
    return value;
  }
};
int main()
{
  int a = nondet_int(), b = nondet_int();
  Entry x(a), y(b);
  assert(x.get_value() == 7);
  assert((x < y) == (a < b));
  assert((x == y) == (a == b));
}
