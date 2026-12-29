#include <cassert>
#include <thread>

int main()
{
  int n = 0;
  std::thread t([&n](int k) { n = k; }, 1);
  assert(n == 0);
  t.join();
}
