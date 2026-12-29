#include <cassert>
#include <deque>
#include <type_traits>

int nondet_int();

int main()
{
  const std::deque<int> d{1, 2, nondet_int()};
  std::deque<int>::const_iterator first = d.begin(), last = d.end();
  assert(last - first == 3 && first <= last && last >= first);

  std::deque<int>::const_reverse_iterator i = d.rbegin();
  assert(*i == d[2]);
  ++i;
  assert(*i == 2 && *(d.crend() - 1) == 1);
  static_assert(std::is_same<decltype(*d.rbegin()), const int &>::value, "");

  std::deque<int> e{3, 4};
  *e.rbegin() = 5;
  i = e.rbegin();
  assert(*i == 5 && e[1] == 5);
  return 0;
}
