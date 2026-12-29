#include <cassert>
#include <thread>

int main()
{
  int sum = 0;
  std::thread t([&sum](int a, int b) { sum = a + b; }, 1, 2);
  t.join();
  assert(sum == 3);
}
