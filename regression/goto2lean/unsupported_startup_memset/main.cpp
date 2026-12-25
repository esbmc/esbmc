#include <string.h>
struct S
{
  S()
  {
    char *p = 0;
    memset(p, 1, 4);
  }
};
S s;
int main()
{
}
