#include <barrier>
int main()
{
  std::barrier<> b(1);
  b.arrive(2);
}
