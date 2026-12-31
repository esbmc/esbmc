/* #13721: fputc can succeed, so the code after a success is checked. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  if (fputc('h', stdout) == EOF)
    return 1;
  assert(0);
}
