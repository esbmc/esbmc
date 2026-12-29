#include <mutex>
#include <thread>

std::mutex a, b;

void run()
{
  std::scoped_lock lock(a, b);
}

int main()
{
  std::thread t(run);
  {
    std::scoped_lock lock(b, a);
    std::scoped_lock again(a);
  }
  t.join();
}
