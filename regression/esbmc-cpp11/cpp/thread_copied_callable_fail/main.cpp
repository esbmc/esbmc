#include <cassert>
#include <memory>
#include <thread>

int seen = 0;

// Can be copied, but not moved. Its template must not be used for the copy.
struct adder
{
  int value;

  explicit adder(int v, int) : value(v)
  {
  }
  adder(const adder &) = default;
  adder(adder &&) = delete;
  template <class T>
  adder(T &&) : value(9)
  {
  }

  void operator()(std::unique_ptr<int> other)
  {
    seen = value * 10 + *other;
  }
};

int main()
{
  const adder a(1, 0);
  std::thread(a, std::unique_ptr<int>(new int(2))).join();
  assert(seen != 12);
}
