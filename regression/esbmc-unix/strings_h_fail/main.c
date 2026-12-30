#define _FORTIFY_SOURCE 0
#include <strings.h>

int main(void)
{
  char a[4];
  bzero(a, 5);
}
