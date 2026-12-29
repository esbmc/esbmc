#include <cassert>
#include <thread>
#include <utility>

int runs = 0;

void run()
{
  runs++;
}

int main()
{
  std::thread a;
  a = std::thread(run);
  std::thread b = std::move(a);
  assert(!a.joinable() && b.joinable());
  b.join();
  assert(runs == 1);
}
