#include <new>

int main()
{
  int *p = static_cast<int *>(operator new(2 * sizeof(int), std::nothrow));
  p[1] = 3;
  operator delete(p, std::nothrow);
  operator delete(operator new[](4, std::nothrow));
}
