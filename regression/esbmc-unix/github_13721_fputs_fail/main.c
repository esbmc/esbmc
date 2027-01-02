/* #13721: fputs can succeed, so the code after a success is checked. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  if (fputs("hello\n", stdout) == EOF)
    return 1;
  assert(0);
}
