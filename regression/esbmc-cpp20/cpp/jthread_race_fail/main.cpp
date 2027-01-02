#include <thread>

int shared;

int main()
{
  std::jthread worker([] { shared = 1; });
  shared = 2;
}
