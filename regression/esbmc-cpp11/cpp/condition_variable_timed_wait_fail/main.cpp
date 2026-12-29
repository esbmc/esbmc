#include <cassert>
#include <chrono>
#include <condition_variable>
#include <mutex>

int main()
{
  std::mutex m;
  std::condition_variable c;
  std::unique_lock<std::mutex> lock(m);
  std::cv_status s = c.wait_for(lock, std::chrono::seconds(1));
  assert(s == std::cv_status::no_timeout);
}
