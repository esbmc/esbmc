#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int nondet_int(void);

int main(void)
{
  char *text;
  if (asprintf(&text, "%d-%s", 42, "ab") < 0)
    return 0;
  assert(strcmp(text, "42-ab") == 0);

  free(text);

  /* The old string is read before the new one replaces it. */
  text = "abc";
  int n = asprintf(&text, "%s!", text);
  if (n < 0)
    return 0;
  assert(n == 4 && strlen(text) == 4 && text[3] == '!');
  free(text);

  int value = nondet_int();
  __ESBMC_assume(value >= 0 && value < 100);
  n = asprintf(&text, "%d", value);
  if (n < 0)
    return 0;
  assert(strlen(text) == n && (n == 1 || n == 2));
  free(text);
  return 0;
}
