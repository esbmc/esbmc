#include <cassert>
#include <thread>

int seen = 0;

// Can be copied, but not moved.
struct adder
{
  int value;

  explicit adder(int v) : value(v)
  {
  }
  adder(const adder &) = default;
  adder(adder &&) = delete;

  void operator()(const adder &other)
  {
    seen = value * 10 + other.value;
  }
};

int main()
{
  adder a(1), b(2);
  std::thread(a, b).join();
  assert(seen != 12);
}
