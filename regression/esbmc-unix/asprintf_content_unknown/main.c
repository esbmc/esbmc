#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int nondet_int(void);

int main(void)
{
  /* Nothing is known of the characters, but the string ends. */
  int width = nondet_int();
  __ESBMC_assume(width >= 0 && width < 5);
  char *text;
  int n = asprintf(&text, "%*d", width, 7);
  if (n < 0)
    return 0;
  __ESBMC_assume(n < 6);
  assert(strlen(text) <= n && text[n] == 0);
  free(text);

  /* NULL here: the result that tells of a failure is discarded. */
  asprintf(&text, "%s", "abc");
  if (text)
    assert(text[2] == 'c' && text[3] == 0);
  free(text);
  return 0;
}
