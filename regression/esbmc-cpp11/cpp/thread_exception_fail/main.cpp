#include <thread>

void run()
{
  throw 1;
}

int main()
{
  std::thread t(run);
  t.join();
}
