#include <cassert>
#include <random>

int main()
{
  std::mt19937 g;
  std::uniform_int_distribution<int> d(6, 1);
  d(g);
}
