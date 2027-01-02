#include <mutex>
#include <thread>

struct Counter
{
  std::mutex mutex;
  int value = 0;
  void add()
  {
    std::lock_guard<std::mutex> lock(mutex);
    value++;
  }
};

Counter counter;

int main()
{
  std::thread worker([] { counter.add(); });
  counter.add();
  worker.join();
}
