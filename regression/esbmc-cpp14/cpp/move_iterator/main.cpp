#include <cassert>
#include <iterator>
#include <memory>

int main()
{
  std::unique_ptr<int> a[2] = {
    std::make_unique<int>(1), std::make_unique<int>(2)};
  auto first = std::make_move_iterator(std::begin(a));
  auto last = std::make_move_iterator(std::end(a));
  assert(last - first == 2 && first < last);
  std::unique_ptr<int> p = *++first;
  assert(*p == 2 && !a[1] && a[0]);
  assert(first.base() == a + 1 && ++first == last);

  int b[3] = {1, 2, 3};
  assert(*std::rbegin(b) == 3 && *std::crbegin(b) == 3);
  assert(std::rend(b) - std::rbegin(b) == 3);
  auto r = std::make_reverse_iterator(b + 2);
  assert(*r == 2 && r > std::rbegin(b) && r < std::rend(b));
}
