#include <cassert>
#include <thread>

int main()
{
  int result = 0;
  std::jthread worker([&result] { result = 5; });
  // Not joined yet.
  assert(result == 5);
}
