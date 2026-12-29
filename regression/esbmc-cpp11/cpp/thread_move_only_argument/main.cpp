#include <cassert>
#include <memory>
#include <thread>
#include <utility>

int value = 0;

void take(std::unique_ptr<int> p)
{
  value = *p;
}

int main()
{
  std::unique_ptr<int> p(new int(3));
  std::thread t(take, std::move(p));
  t.join();
  assert(value == 3 && !p);
}
