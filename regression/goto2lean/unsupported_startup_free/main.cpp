#include <stdlib.h>
struct S
{
  S()
  {
    int x;
    free(&x);
  }
};
S s;
int main()
{
}
