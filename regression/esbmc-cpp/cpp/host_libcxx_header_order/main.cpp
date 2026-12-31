#include <ctype.h>

#ifndef HOST_LIBCXX_CTYPE
#  error the C library's <ctype.h> hides libc++'s
#endif

int main()
{
  __ESBMC_assert(toupper('a') == 65, "toupper");
}
