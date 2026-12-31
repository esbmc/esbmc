#include <cassert>
#include <memory>

template <class T>
struct Proxy
{
  T p;
  constexpr T operator->() const noexcept
  {
    return p;
  }
};

int main()
{
  static_assert(std::to_address(static_cast<int *>(nullptr)) == nullptr);
  int value = 42;
  static_assert(std::pointer_traits<int *>::pointer_to(value) == &value);
  Proxy<Proxy<int *>> nested{{&value}};
  assert(std::to_address(&value) == &value);
  assert(std::to_address(nested) == &value);
  std::unique_ptr<int> owned(new int(7));
  assert(std::to_address(owned) == owned.get());
}
