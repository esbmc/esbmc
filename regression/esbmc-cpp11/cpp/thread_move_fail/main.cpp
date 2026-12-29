#include <thread>

void run()
{
}

int main()
{
  std::thread a(run);
  a = std::thread();
}
