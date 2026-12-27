// As printf_bug_2: under --32, long is 32 bits wide, so the constant becomes
// -1486618624 and printf writes 12 characters, newline included.
#include <stdio.h>
#include <assert.h>
int main()
{
  long s = 1000000000000000000;
  int x = printf("%ld\n", s);
  assert(x == 12);
}
