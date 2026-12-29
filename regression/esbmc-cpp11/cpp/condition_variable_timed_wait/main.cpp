#include <cassert>
#include <chrono>
#include <condition_variable>
#include <mutex>

int main()
{
  std::mutex m;
  std::condition_variable c;
  std::unique_lock<std::mutex> lock(m);
  bool ready = false;
  assert(
    !c.wait_for(lock, std::chrono::seconds(1), [&ready] { return ready; }));
  assert(lock.owns_lock());

  ready = true;
  auto now = std::chrono::steady_clock::now();
  assert(c.wait_until(lock, now, [&ready] { return ready; }));
}
