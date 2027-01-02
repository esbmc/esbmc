#include <thread>

int main()
{
  int shared = 0;
  std::thread worker([&shared] { shared = 1; });
  shared = 2;
  worker.join();
}
