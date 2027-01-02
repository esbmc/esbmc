#include <stdlib.h>
struct S
{
  S()
  {
    int x;
    void *p = realloc(&x, 8);
  }
};
S s;
int main()
{
}
