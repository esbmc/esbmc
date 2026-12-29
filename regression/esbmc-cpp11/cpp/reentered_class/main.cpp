#include <cassert>
#include <memory>

struct Derived;

struct Base
{
  virtual int read(const Derived &other) const = 0;
  virtual ~Base() = default;
};

struct Derived : Base
{
  std::unique_ptr<Base> next;
  int value = 4;

  explicit Derived(std::unique_ptr<Base> n) : next(std::move(n))
  {
  }
  int read(const Derived &other) const override
  {
    return other.value;
  }
};

int main()
{
  Derived d(nullptr);
  const Base &b = d;
  assert(b.read(d) == 4);
}
