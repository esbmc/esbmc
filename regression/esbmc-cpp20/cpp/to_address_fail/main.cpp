#include <cassert>
#include <memory>

struct Handle
{
  int *p;
  int *operator->() const noexcept
  {
    return nullptr;
  }
};

template <>
struct std::pointer_traits<Handle>
{
  static int *to_address(const Handle &h) noexcept
  {
    return h.p;
  }
};

int main()
{
  int value = 42;
  Handle h{&value};
  // The pointer_traits customization takes precedence over operator->.
  assert(std::to_address(h) == nullptr);
}
