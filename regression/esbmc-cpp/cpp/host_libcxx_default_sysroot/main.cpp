#include <ctype.h>

int main()
{
  __ESBMC_assert(toupper('a') == 65, "toupper");
}
