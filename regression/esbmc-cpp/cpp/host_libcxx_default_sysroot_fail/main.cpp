#include <ctype.h>

int main()
{
  __ESBMC_assert(toupper('a') == 97, "toupper");
}
