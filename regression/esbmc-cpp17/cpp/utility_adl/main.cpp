#include <cassert>
#include <utility>

namespace app
{
struct Node
{
};

template <class T>
T &&move(T &&) = delete;

template <class T>
T &&forward(std::remove_reference_t<T> &) = delete;
} // namespace app

int main()
{
  app::Node a, b;
  auto *left = &a;
  auto *right = &b;
  std::swap(left, right);
  assert(left == &b && right == &a);
  auto *old = std::exchange(left, right);
  assert(old == &b && left == &a);

  auto pair = std::make_pair(left, old);
  std::pair<const app::Node *, const app::Node *> converted(std::move(pair));
  assert(converted.first == &a && converted.second == &b);
}
