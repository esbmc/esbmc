#include <new>

int main()
{
  int *p = static_cast<int *>(operator new(sizeof(int)));
  *p = 1;
  operator delete(p);
  return *p;
}
