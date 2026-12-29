#include <cassert>
#include <chrono>

int main()
{
  using namespace std::chrono_literals;
  assert(1h == 3600ms);
}
