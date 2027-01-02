#include <thread>

struct Counter
{
  int value = 0;
  void add()
  {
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
